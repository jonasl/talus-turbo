// Statistical checks of the gemma4 exact speculative sampling wiring
// (`serve::ssamp_dist` + `serve::ssamp_decide` over `talus_spec::ssamp`).
//
// The invariant under test: a sampled request decoded through ssamp rounds
// emits tokens with the same law as plain sequential sampling from the target
// distribution — whatever q the drafter proposes.  Two layers:
//
// 1. `judge` acceptance matches Σ min(p, q) (the theoretical rate) and the
//    residual replacement is distributed as norm(max(0, p − q)).
// 2. End-to-end round invariance on a CPU model of target + drafter: the joint
//    law of the first two emitted tokens under ssamp rounds vs plain sequential
//    sampling agrees within chi-square bounds.

use super::serve::{ssamp_decide, ssamp_dist};
use talus_spec::sampling::{make_dist, sample_from_logits, Mt19937_64, SampCfg};
use talus_spec::ssamp::{chi2_critical, chi2_tv, draft_from, judge, SparseDist, Verdict};

const V: usize = 16;

fn hash(a: u64) -> u64 {
    let mut z = a.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(h: u64) -> f32 {
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

/// The CPU "target": logits for the next token given a history.
fn target_logits(hist: &[i32]) -> Vec<f32> {
    let a = *hist.last().unwrap_or(&0) as u64;
    let b = if hist.len() >= 2 {
        hist[hist.len() - 2] as u64
    } else {
        7
    };
    (0..V)
        .map(|v| {
            5.0 * unit(hash(
                a * 1_000_003 + b * 1009 + v as u64 + 17 * hist.len() as u64,
            )) - 2.0
        })
        .collect()
}

/// The CPU "drafter": a noisier, sharper view of the target.
fn draft_logits(hist: &[i32]) -> Vec<f32> {
    let t = target_logits(hist);
    let a = *hist.last().unwrap_or(&0) as u64;
    (0..V)
        .map(|v| 0.85 * t[v] + 1.6 * unit(hash(a * 29 + v as u64 * 3 + 11)) - 0.8)
        .collect()
}

fn cfg() -> SampCfg {
    SampCfg {
        temp: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..SampCfg::default()
    }
}

/// `ssamp_dist` reproduces the plain sampler's distribution: sampling many
/// tokens from the sparse dist vs `sample_from_logits` on the same row gives
/// statistically identical marginals (both go through make_dist/sample).
#[test]
fn ssamp_dist_matches_plain_sampler() {
    let c = cfg();
    let logits: Vec<Vec<f32>> = (0..8).map(|h| target_logits(&[h])).collect();
    let n = 40_000;
    let mut counts_a = vec![0u64; V]; // via ssamp_dist + draw
    let mut counts_b = vec![0u64; V]; // via sample_from_logits
    let mut scratch = vec![0f32; V];
    for (trial, row) in logits.iter().enumerate() {
        let p = ssamp_dist(row, &c, &[], &mut scratch);
        let mut rng_a = Mt19937_64::new(1_000 + trial as u64);
        let mut rng_b = Mt19937_64::new(1_000 + trial as u64);
        for _ in 0..n / logits.len() {
            counts_a[p.draw(&mut rng_a) as usize] += 1;
            counts_b[sample_from_logits(row, &c, &[], &mut rng_b) as usize] += 1;
        }
    }
    // Expected law: the seed-averaged target row distribution (mixture).
    let per_row: Vec<Vec<f64>> = logits
        .iter()
        .map(|row| {
            let mut d = vec![0f32; V];
            make_dist(row, V as i32, &c, &[], &mut d);
            d.iter().map(|&v| v as f64).collect()
        })
        .collect();
    let expected: Vec<f64> = (0..V)
        .map(|v| per_row.iter().map(|row| row[v]).sum::<f64>() / per_row.len() as f64)
        .collect();
    let (chi2, df, _tv) = chi2_tv(&counts_a, &expected);
    assert!(
        chi2 <= chi2_critical(df, 1e-6),
        "ssamp_dist law off: chi2 {chi2} > {}",
        chi2_critical(df, 1e-6)
    );
    let (chi2b, dfb, _) = chi2_tv(&counts_b, &expected);
    assert!(
        chi2b <= chi2_critical(dfb, 1e-6),
        "plain sampler law off: {chi2b}"
    );
}

/// `judge` accepts at the theoretical Σ min(p, q) rate for drafts drawn from
/// q, and a rejection's replacement follows the residual law.
#[test]
fn judge_law_and_residual() {
    let c = cfg();
    let row_p = target_logits(&[3]);
    let row_q = draft_logits(&[3]);
    let mut scratch = vec![0f32; V];
    let p = ssamp_dist(&row_p, &c, &[], &mut scratch);
    let q = ssamp_dist(&row_q, &c, &[], &mut scratch);

    // Theoretical acceptance: Σ min(p, q) over the union support.
    let mut overlap = 0.0;
    for (&id, &pv) in p.ids.iter().zip(p.p.iter()) {
        let qv = q.prob(id);
        overlap += pv.min(qv);
    }

    let n = 60_000;
    let mut accepts = 0u64;
    let mut rej_counts = vec![0u64; V];
    let mut rng = Mt19937_64::new(77);
    for _ in 0..n {
        let x = draft_from(&q, &mut rng);
        match judge(&p, &q, x, &mut rng) {
            Verdict::Accept => accepts += 1,
            Verdict::Reject(y) => rej_counts[y as usize] += 1,
        }
    }
    let rate = accepts as f64 / n as f64;
    // Binomial std at n=60k: sqrt(rate(1-rate)/n) ~ 0.002; allow 8 sigma.
    let sigma = (rate * (1.0 - rate) / n as f64).sqrt();
    assert!(
        (rate - overlap).abs() < 8.0 * sigma + 1e-3,
        "acceptance {rate} vs Σmin(p,q) {overlap}"
    );

    // Residual law: replacements match norm(max(0, p − q)) conditional on rejection.
    let mut res = SparseDist {
        ids: p.ids.clone(),
        p: p.p.clone(),
    };
    for (&qid, &qv) in q.ids.iter().zip(q.p.iter()) {
        if let Some(k) = res.ids.iter().position(|&t| t == qid) {
            res.p[k] = (res.p[k] - qv).max(0.0);
        }
    }
    res.normalize();
    let rej_total: u64 = rej_counts.iter().sum();
    if rej_total > 1_000 && !res.is_empty() {
        let expected: Vec<f64> = (0..V).map(|v| res.prob(v as i32)).collect();
        let (chi2, df, _) = chi2_tv(&rej_counts, &expected);
        assert!(
            chi2 <= chi2_critical(df, 1e-6),
            "residual law off: chi2 {chi2}"
        );
    }
}

/// End-to-end round invariance on a CPU model of target + drafter: the joint
/// law of the first two emitted tokens under ssamp rounds (D=2, including the
/// rejection-replacement and bonus paths through [`ssamp_decide`]) equals plain
/// sequential sampling's within chi-square bounds.  This is the wiring gate
/// for the serve loop's decision path — row/draft/q alignment errors or a
/// wrong penalty history would show up here.
#[test]
fn ssamp_rounds_match_sequential_law() {
    let c = cfg();
    let d = 2usize;
    let n_trials = 60_000;
    let mut joint_ssamp = vec![0u64; V * V];
    let mut joint_seq = vec![0u64; V * V];
    let mut scratch = vec![0f32; V];

    for trial in 0..n_trials {
        let seed = (trial % 97) as i32; // a small history spread, both arms identical
        let hist0 = [seed];

        // --- plain sequential arm: two tokens straight from the target ---
        {
            let mut rng = Mt19937_64::new(trial as u64 + 1);
            let row1 = target_logits(&hist0);
            let t1 = sample_from_logits(&row1, &c, &[], &mut rng);
            let row2 = target_logits(&[seed, t1]);
            let t2 = sample_from_logits(&row2, &c, &[], &mut rng);
            joint_seq[(t1 as usize) * V + t2 as usize] += 1;
        }

        // --- ssamp arm: two chained drafts from q (the CPU model of the
        // engine's in-chain draws), one verify window, one decide ---
        let mut rng = Mt19937_64::new(trial as u64 + 1);
        let mut qs = Vec::with_capacity(d);
        let mut drafts = Vec::with_capacity(d);
        let q0 = ssamp_dist(&draft_logits(&hist0), &c, &[], &mut scratch);
        qs.push(q0);
        let x0 = draft_from(qs.last().unwrap(), &mut rng);
        drafts.push(x0);
        let q1 = ssamp_dist(&draft_logits(&[seed, x0]), &c, &[], &mut scratch);
        qs.push(q1);
        let x1 = draft_from(qs.last().unwrap(), &mut rng);
        drafts.push(x1);

        // Verify window rows: row i predicts the token after batch[i].
        let mut rows = Vec::with_capacity((d + 1) * V);
        rows.extend_from_slice(&target_logits(&hist0)); // row 0 (seed)
        rows.extend_from_slice(&target_logits(&[seed, x0])); // row 1
        rows.extend_from_slice(&target_logits(&[seed, x0, x1])); // row 2 (bonus)

        let (acc, tok) = ssamp_decide(
            &mut rows,
            V,
            0.0, // the CPU model's rows carry no softcap
            &drafts,
            &qs,
            &c,
            hist0.as_slice(),
            &mut scratch,
            &mut rng,
        );
        // The round's emissions: accepted drafts, then the decide token
        // (residual replacement at the first rejection, or the all-accepted
        // bonus).  When the round ends before two tokens, the continuation is
        // law-equivalent to sampling the target at the new prefix.
        let t1 = if acc >= 1 { drafts[0] } else { tok };
        let t2 = if acc >= 2 {
            drafts[1]
        } else if acc == 1 {
            tok // correction at position 1 (a rejection) — decide's token
        } else {
            // The round ended at position 0; the continuation is law-equivalent
            // to sampling the target directly at the new prefix.
            let row = target_logits(&[seed, t1]);
            sample_from_logits(&row, &c, &[], &mut rng)
        };
        joint_ssamp[(t1 as usize) * V + t2 as usize] += 1;
    }

    // Expected law: the seed-averaged sequential two-token distribution.
    let mut expected = vec![0f64; V * V];
    for seed in 0..97i32 {
        let row1 = target_logits(&[seed]);
        let mut d1 = vec![0f32; V];
        make_dist(&row1, V as i32, &c, &[], &mut d1);
        for t1 in 0..V {
            if d1[t1] <= 0.0 {
                continue;
            }
            let row2 = target_logits(&[seed, t1 as i32]);
            let mut d2 = vec![0f32; V];
            make_dist(&row2, V as i32, &c, &[], &mut d2);
            for t2 in 0..V {
                expected[t1 * V + t2] += d1[t1] as f64 * d2[t2] as f64 / 97.0;
            }
        }
    }
    let (chi2, df, tv) = chi2_tv(&joint_ssamp, &expected);
    assert!(
        chi2 <= chi2_critical(df, 1e-9),
        "ssamp joint law off: chi2 {chi2} > {} (tv {tv})",
        chi2_critical(df, 1e-9)
    );
    let (chi2s, dfs, tvs) = chi2_tv(&joint_seq, &expected);
    assert!(
        chi2s <= chi2_critical(dfs, 1e-9),
        "sequential arm drifted: {chi2s} (tv {tvs})"
    );
}
