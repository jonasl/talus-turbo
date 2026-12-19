//! Online-calibrated hybrid speculative draft policy (MTP + zero-cost lookup bypass + chaining).
//!
//! Tracks smoothed EMA latency for MTP rounds (`mtp_ms` / `mtp_toks`), per-window verify latency
//! (`verify_ms[w]`), and decayed Beta-smoothed continuation probabilities for standalone lookup
//! bypass vs chaining lookup drafts behind an MTP proposal.

/// Online-calibrated cost model choosing between MTP-only, lookup bypass, and MTP+lookup chaining.
#[derive(Debug, Clone)]
pub struct HybridSpecPolicy {
    max_verify_rows: usize,
    mtp_tps: f64,
    mtp_ms: f64,
    mtp_toks: f64,
    verify_ms: Vec<f64>,
    ok: [f64; 4],
    bad: [f64; 4],
    cok: [f64; 4],
    cbad: [f64; 4],
}

impl HybridSpecPolicy {
    const PRIOR_Q: [f64; 4] = [0.76, 0.89, 0.95, 0.97];
    const PRIOR_CQ: [f64; 4] = [0.65, 0.82, 0.92, 0.96];
    const PRIOR_N: f64 = 4.0;
    const DECAY: f64 = 0.97;

    /// Creates a policy with an empirical linear verify-cost prior (`base_verify_ms + per_row_ms * (w - 1)`).
    pub fn new(
        max_verify_rows: usize,
        init_mtp_toks: f64,
        init_mtp_ms: f64,
        base_verify_ms: f64,
        per_row_ms: f64,
    ) -> Self {
        let cap = max_verify_rows.max(2);
        let mut verify_ms = vec![0.0f64; cap + 1];
        for (w, slot) in verify_ms.iter_mut().enumerate().skip(1) {
            *slot = base_verify_ms + per_row_ms * (w - 1) as f64;
        }
        Self {
            max_verify_rows: cap,
            mtp_tps: init_mtp_toks / init_mtp_ms.max(1.0),
            mtp_ms: init_mtp_ms,
            mtp_toks: init_mtp_toks,
            verify_ms,
            ok: [0.0; 4],
            bad: [0.0; 4],
            cok: [0.0; 4],
            cbad: [0.0; 4],
        }
    }

    /// NemoChonk 512-expert `gfx1151` empirical priors (`MAX_VERIFY_ROWS = 16`).
    pub fn nemochonk_default() -> Self {
        Self::new(16, 2.3, 60.0, 34.0, 2.2)
    }

    #[inline]
    pub fn max_verify_rows(&self) -> usize {
        self.max_verify_rows
    }

    #[inline]
    fn bucket(match_len: i32) -> usize {
        if match_len < 6 {
            0
        } else if match_len < 12 {
            1
        } else if match_len < 24 {
            2
        } else {
            3
        }
    }

    #[inline]
    pub fn lookup_q(&self, match_len: i32) -> f64 {
        let b = Self::bucket(match_len);
        (self.ok[b] + Self::PRIOR_N * Self::PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + Self::PRIOR_N)
    }

    #[inline]
    pub fn chain_q(&self, match_len: i32) -> f64 {
        let b = Self::bucket(match_len);
        (self.cok[b] + Self::PRIOR_N * Self::PRIOR_CQ[b])
            / (self.cok[b] + self.cbad[b] + Self::PRIOR_N)
    }

    /// Chooses how many suffix/copy drafts to run standalone (bypassing MTP), or `0` to keep MTP.
    pub fn choose_suffix(&self, k_avail: usize, match_len: i32, sampled: bool) -> usize {
        let min_m = if sampled { 8 } else { 4 };
        if k_avail < 2 || match_len < min_m {
            return 0;
        }
        let max_k = k_avail.min(self.max_verify_rows - 1);
        let q = self.lookup_q(match_len).clamp(0.0, 0.995);
        let mut e = 1.0;
        let mut qi = 1.0;
        let mut best_tps = self.mtp_tps * 1.03;
        let mut best_k = 0usize;
        for k in 1..=max_k {
            qi *= q;
            e += qi;
            if k >= 2 {
                let tps = e / self.verify_ms[k + 1].max(1.0);
                if tps > best_tps {
                    best_tps = tps;
                    best_k = k;
                }
            }
        }
        best_k
    }

    /// Chooses how many lookup drafts to chain after an MTP window of width `w_mtp`.
    pub fn choose_chain(
        &self,
        w_mtp: usize,
        k_avail: usize,
        match_len: i32,
        sampled: bool,
    ) -> usize {
        let min_m = if sampled { 6 } else { 4 };
        let max_k = k_avail.min(self.max_verify_rows.saturating_sub(w_mtp));
        if max_k == 0 || match_len < min_m || w_mtp >= self.max_verify_rows {
            return 0;
        }
        let p_reach = if sampled { 0.45 } else { 0.72 };
        let q = self.chain_q(match_len).clamp(0.0, 0.995);
        let base_ms = self.mtp_ms.max(10.0);
        let base_tps = self.mtp_toks / base_ms;
        let mut best_tps = base_tps * 1.02;
        let mut best_k = 0usize;
        let mut gain = 0.0;
        let mut qi = 1.0;
        for k in 1..=max_k {
            qi *= q;
            gain += qi;
            let extra_ms = (self.verify_ms[w_mtp + k] - self.verify_ms[w_mtp]).max(0.5);
            let tps = (self.mtp_toks + p_reach * gain) / (base_ms + extra_ms);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Updates smoothed MTP round throughput and latency.
    pub fn observe_mtp(&mut self, accepted: usize, round_ms: f64) {
        let toks = (accepted + 1) as f64;
        let ms = round_ms.clamp(5.0, 2000.0);
        self.mtp_toks = 0.92 * self.mtp_toks + 0.08 * toks;
        self.mtp_ms = 0.92 * self.mtp_ms + 0.08 * ms;
        self.mtp_tps = self.mtp_toks / self.mtp_ms.max(1.0);
    }

    /// Updates verify-window latency and standalone lookup continuation probability.
    pub fn observe_lookup(
        &mut self,
        w: usize,
        proposed: usize,
        accepted: usize,
        match_len: i32,
        round_ms: f64,
    ) {
        if (1..=self.max_verify_rows).contains(&w) {
            let ms = round_ms.clamp(5.0, 2000.0);
            self.verify_ms[w] = 0.85 * self.verify_ms[w] + 0.15 * ms;
        }
        if match_len > 0 && proposed > 0 {
            let b = Self::bucket(match_len);
            self.ok[b] = Self::DECAY * self.ok[b] + accepted as f64;
            self.bad[b] = Self::DECAY * self.bad[b] + if accepted < proposed { 1.0 } else { 0.0 };
        }
    }

    /// Updates chained lookup continuation probability.
    pub fn observe_chain(&mut self, proposed: usize, accepted: usize, match_len: i32) {
        if match_len > 0 && proposed > 0 {
            let b = Self::bucket(match_len);
            self.cok[b] = Self::DECAY * self.cok[b] + accepted as f64;
            self.cbad[b] = Self::DECAY * self.cbad[b] + if accepted < proposed { 1.0 } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_suffix_and_chain_respond_to_observations() {
        let mut p = HybridSpecPolicy::nemochonk_default();
        assert_eq!(p.max_verify_rows(), 16);
        assert_eq!(p.choose_suffix(8, 2, false), 0); // below min match
        assert!(p.choose_suffix(8, 20, false) >= 2); // strong match bypasses MTP
        assert!(p.choose_chain(4, 6, 16, false) >= 1);

        // Poor lookup acceptance collapses bypass back to 0.
        for _ in 0..40 {
            p.observe_lookup(6, 5, 0, 20, 48.0);
        }
        assert!(p.lookup_q(20) < 0.2);
        assert_eq!(p.choose_suffix(8, 20, false), 0);

        // Strong MTP observation updates mtp_tps cleanly.
        let before = p.mtp_tps;
        for _ in 0..10 {
            p.observe_mtp(4, 30.0);
        }
        assert!(p.mtp_tps > before);
    }
}
