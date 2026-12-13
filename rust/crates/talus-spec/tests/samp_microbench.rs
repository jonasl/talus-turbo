// Microbenchmark for the sampled-path host cost: make_dist + sparse-dist
// conversion at chat sampling params (temp 1.0, top_p 0.95, top_k unset).
// Run: cargo test -p talus-spec --release samp_microbench -- --ignored --nocapture
//
// Documents the top_k cliff: with top_k unset the full-vocab comparator sort
// costs ~20 ms/call at 262K vocab, vs ~0.23 ms with top_k=64 (the server's
// default clamp).  Production requests always carry top_k, so this path is a
// probe, not a gate — hence #[ignore].

use std::time::Instant;
use talus_spec::sampling::{make_dist, SampCfg};

fn synth_logits(v: usize, seed: u64) -> Vec<f32> {
    // Roughly LLM-like: a few large logits, exponential-ish tail.
    let mut x = rand_like(seed, v);
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = if i < 8 {
            12.0 - i as f32
        } else {
            (*xi % 6.0) - 3.0
        };
    }
    x
}

fn rand_like(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 1000003) as f32) / 100000.0
        })
        .collect()
}

#[test]
#[ignore]
fn samp_microbench() {
    let v = 262_144usize;
    let logits = synth_logits(v, 42);
    let cfg = SampCfg {
        temp: 1.0,
        top_p: 0.95,
        ..Default::default()
    };
    let mut dist = vec![0.0f32; v];
    // warmup
    make_dist(&logits, v as i32, &cfg, &[], &mut dist);

    let n = 20;
    let t0 = Instant::now();
    let mut nz_total = 0usize;
    for _ in 0..n {
        make_dist(&logits, v as i32, &cfg, &[], &mut dist);
        // ssamp_dist's sparse collection pass
        nz_total += dist.iter().filter(|&&p| p > 0.0).count();
    }
    let dt = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
    println!(
        "make_dist+collect: {dt:.3} ms/call, mean nonzero {}",
        nz_total / n
    );

    // Split: how long is just the zero-fill+scan vs the sort? Time a bare scan.
    let t1 = Instant::now();
    for _ in 0..n {
        std::hint::black_box(dist.iter().filter(|&&p| p > 0.0).count());
    }
    println!(
        "collect-only: {:.3} ms/call",
        t1.elapsed().as_secs_f64() * 1e3 / n as f64
    );

    // top_k=64 comparison (fast branch of select_top_k_cands)
    let cfg64 = SampCfg {
        temp: 1.0,
        top_p: 0.95,
        top_k: 64,
        ..Default::default()
    };
    make_dist(&logits, v as i32, &cfg64, &[], &mut dist);
    let t2 = Instant::now();
    for _ in 0..n {
        make_dist(&logits, v as i32, &cfg64, &[], &mut dist);
    }
    println!(
        "make_dist top_k=64: {:.3} ms/call",
        t2.elapsed().as_secs_f64() * 1e3 / n as f64
    );
}
