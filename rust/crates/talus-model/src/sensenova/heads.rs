//! Pure-Rust F32 prediction heads and structured answer statistics for SenseNova-Decision-4B.
//!
//! Matches `sensenova_decision/model.py` and `src/llama.cpp/tools/server/server-decision.cpp`
//! bit-for-bit on the readout math:
//! - Classification (`cls.output`): linear projection on `hidden[S - 1]`, optional temperature &
//!   score bias, softmax, choice/score/noul statistics and tie-breaking.
//! - Localization (`ScalarHead`): per-slot `LayerNorm(eps=1e-5)` -> flatten -> `Linear` ->
//!   `SiLU` -> `Linear` -> `sigmoid` for bbox (4 coords + 4-slot IoU) and temporal grounding
//!   (2 normalized timestamps + 2-slot temporal IoU).

use talus_core_api::{CoreError, Result};

const LAYER_NORM_EPS: f32 = 1e-5;

/// Classification linear head (`cls.output.weight [n_classes, n_embd]` + optional bias).
#[derive(Clone, Debug)]
pub struct ClsHead {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub n_embd: usize,
    pub n_classes: usize,
}

impl ClsHead {
    /// Compute the first `n_out` classification logits for one normalized hidden state `h[n_embd]`.
    pub fn forward(&self, h: &[f32], n_out: usize) -> Result<Vec<f32>> {
        if h.len() != self.n_embd {
            return Err(CoreError::InvalidArgument {
                reason: format!("cls_head: hidden len {} != {}", h.len(), self.n_embd),
            });
        }
        if n_out == 0 || n_out > self.n_classes {
            return Err(CoreError::InvalidArgument {
                reason: format!("cls_head: n_out {n_out} outside 1..={}", self.n_classes),
            });
        }
        let mut out = Vec::with_capacity(n_out);
        for row in 0..n_out {
            let w = &self.weight[row * self.n_embd..(row + 1) * self.n_embd];
            let mut acc = 0.0f64;
            for (&a, &b) in w.iter().zip(h.iter()) {
                acc += (a as f64) * (b as f64);
            }
            if let Some(ref bias) = self.bias {
                acc += bias[row] as f64;
            }
            let val = acc as f32;
            if !val.is_finite() {
                return Err(CoreError::InvalidArgument {
                    reason: "non-finite classification logit".into(),
                });
            }
            out.push(val);
        }
        Ok(out)
    }
}

/// Localization / quality MLP head (`ScalarHead` in `sensenova_decision/model.py`).
///
/// For `slots == 1`: applies independently to each marker row (`4` rows for bbox, `2` for time).
/// For `slots > 1`: applies `LayerNorm` to each of the `slots` rows, flattens to `[slots * hidden_size]`,
/// and produces one scalar confidence score.
#[derive(Clone, Debug)]
pub struct ScalarHead {
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    /// Row-major `[width, slots * hidden_size]`.
    pub in_w: Vec<f32>,
    pub in_b: Vec<f32>,
    /// Length `width`.
    pub out_w: Vec<f32>,
    pub out_b: f32,
    pub hidden_size: usize,
    pub width: usize,
    pub slots: usize,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn layer_norm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + eps as f64).sqrt();
    for i in 0..x.len() {
        let norm = ((x[i] as f64 - mean) * inv_std) as f32;
        dst[i] = norm * w[i] + b[i];
    }
}

impl ScalarHead {
    /// Evaluate on `states` (`n_rows` contiguous rows of `hidden_size`).
    /// - When `slots == 1`, returns `n_rows` sigmoid-activated scalars.
    /// - When `slots > 1`, requires `n_rows == slots` and returns 1 sigmoid-activated scalar.
    pub fn forward_sigmoid(&self, states: &[f32], n_rows: usize) -> Result<Vec<f32>> {
        if states.len() != n_rows * self.hidden_size {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "scalar_head: states len {} != {} * {}",
                    states.len(),
                    n_rows,
                    self.hidden_size
                ),
            });
        }
        let mut normed = vec![0.0f32; n_rows * self.hidden_size];
        for r in 0..n_rows {
            let off = r * self.hidden_size;
            layer_norm_row(
                &states[off..off + self.hidden_size],
                &self.norm_w,
                &self.norm_b,
                LAYER_NORM_EPS,
                &mut normed[off..off + self.hidden_size],
            );
        }

        let in_dim = self.slots * self.hidden_size;
        let out_count = if self.slots == 1 {
            n_rows
        } else {
            if n_rows != self.slots {
                return Err(CoreError::InvalidArgument {
                    reason: format!(
                        "scalar_head: expected {} slot rows, got {n_rows}",
                        self.slots
                    ),
                });
            }
            1
        };

        let mut results = Vec::with_capacity(out_count);
        for o in 0..out_count {
            let feat = &normed[o * in_dim..(o + 1) * in_dim];
            let mut sum = self.out_b as f64;
            for j in 0..self.width {
                let row = &self.in_w[j * in_dim..(j + 1) * in_dim];
                let mut dot = self.in_b[j] as f64;
                for (&a, &b) in row.iter().zip(feat.iter()) {
                    dot += (a as f64) * (b as f64);
                }
                let act = silu_f32(dot as f32);
                sum += (self.out_w[j] as f64) * (act as f64);
            }
            let prob = sigmoid_f32(sum as f32);
            if !prob.is_finite() {
                return Err(CoreError::InvalidArgument {
                    reason: "non-finite localization prediction".into(),
                });
            }
            results.push(prob);
        }
        Ok(results)
    }
}

/// All five SenseNova-Decision prediction heads loaded in host F32.
#[derive(Clone, Debug)]
pub struct DecisionHeads {
    pub cls: ClsHead,
    pub bbox: Option<ScalarHead>,
    pub bbox_quality: Option<ScalarHead>,
    pub time: Option<ScalarHead>,
    pub time_quality: Option<ScalarHead>,
}

/// Compute calibrated softmax probabilities in `f64` from raw logits, optional temperature, and optional score bias.
pub fn calibrated_softmax(
    logits: &[f32],
    temperature: f32,
    bias: Option<&[f32]>,
) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(CoreError::InvalidArgument {
            reason: "empty classification logits".into(),
        });
    }
    if !(temperature > 0.0 && temperature.is_finite()) {
        return Err(CoreError::InvalidArgument {
            reason: format!("invalid temperature {temperature}"),
        });
    }
    let mut adjusted = Vec::with_capacity(logits.len());
    let mut max_l = f64::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            return Err(CoreError::InvalidArgument {
                reason: "non-finite classification logit".into(),
            });
        }
        let b = bias.and_then(|s| s.get(i).copied()).unwrap_or(0.0) as f64;
        let v = (l as f64 + b) / (temperature as f64);
        if v > max_l {
            max_l = v;
        }
        adjusted.push(v);
    }
    let mut probs = Vec::with_capacity(adjusted.len());
    let mut sum = 0.0f64;
    for v in adjusted {
        let e = (v - max_l).exp();
        sum += e;
        probs.push(e);
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return Err(CoreError::InvalidArgument {
            reason: "softmax underflow/overflow".into(),
        });
    }
    for p in &mut probs {
        *p /= sum;
    }
    Ok(probs)
}

/// First-max argmax (ties resolve in favor of the earliest option, matching Python `max` / C++ `std::max_element`).
pub fn argmax_first(probs: &[f64]) -> usize {
    let mut best = 0usize;
    let mut best_p = f64::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best = i;
        }
    }
    best
}

/// Choice confidence: `(n * p_max - 1) / (n - 1)`, clamped to `[0, 1]` (`1.0` when `n == 1`).
pub fn choice_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n <= 1 {
        return 1.0;
    }
    let best = argmax_first(probs);
    let nf = n as f64;
    ((nf * probs[best] - 1.0) / (nf - 1.0)).max(0.0)
}

/// Ordinal score expected value and concentration confidence around the modal level.
pub fn score_stats(probs: &[f64]) -> (f64, f64) {
    let n = probs.len();
    let mean: f64 = probs.iter().enumerate().map(|(i, &p)| (i as f64) * p).sum();
    if n <= 1 {
        return (mean, 1.0);
    }
    let mode = argmax_first(probs) as f64;
    let dist: f64 = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| p * ((i as f64) - mode).abs())
        .sum();
    let midpoint = (n - 1) as f64 / 2.0;
    let uniform: f64 = (0..n).map(|i| ((i as f64) - midpoint).abs()).sum::<f64>() / (n as f64);
    let conf = if uniform > 0.0 {
        (1.0 - dist / uniform).max(0.0)
    } else {
        1.0
    };
    (mean, conf)
}

/// Normalized bounding box `[x1, y1, x2, y2]` (`x1 <= x2, y1 <= y2`) + `predicted_iou`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BboxPrediction {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub confidence: f64,
}

impl BboxPrediction {
    pub fn from_raw(coords: &[f32], quality: f32) -> Result<Self> {
        if coords.len() != 4 {
            return Err(CoreError::InvalidArgument {
                reason: format!("bbox expects 4 coords, got {}", coords.len()),
            });
        }
        let (x1, y1, x2, y2) = (
            coords[0] as f64,
            coords[1] as f64,
            coords[2] as f64,
            coords[3] as f64,
        );
        Ok(Self {
            x1: x1.min(x2),
            y1: y1.min(y2),
            x2: x1.max(x2),
            y2: y1.max(y2),
            confidence: quality as f64,
        })
    }
}

/// Normalized + seconds temporal grounding segment + `predicted_temporal_iou`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalPrediction {
    pub norm_start: f64,
    pub norm_end: f64,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration: f64,
    pub confidence: f64,
}

impl TemporalPrediction {
    pub fn from_raw(coords: &[f32], quality: f32, duration: f64) -> Result<Self> {
        if coords.len() != 2 {
            return Err(CoreError::InvalidArgument {
                reason: format!("temporal expects 2 coords, got {}", coords.len()),
            });
        }
        let a = coords[0] as f64;
        let b = coords[1] as f64;
        let (norm_start, norm_end) = (a.min(b), a.max(b));
        Ok(Self {
            norm_start,
            norm_end,
            start_sec: norm_start * duration,
            end_sec: norm_end * duration,
            duration,
            confidence: quality as f64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_and_score_stats_match_reference_formulas() {
        let p = calibrated_softmax(&[2.0, 0.0, 0.0], 1.0, None).unwrap();
        assert_eq!(argmax_first(&p), 0);
        let c = choice_confidence(&p);
        let expected_c = (3.0 * p[0] - 1.0) / 2.0;
        assert!((c - expected_c).abs() < 1e-12);

        // Single-option confidence is 1.0.
        assert_eq!(choice_confidence(&[1.0]), 1.0);
        assert_eq!(score_stats(&[1.0]), (0.0, 1.0));

        // Uniform 3-level score has mean 1.0 and confidence 0.0.
        let (mean, sc) = score_stats(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
        assert!((mean - 1.0).abs() < 1e-12);
        assert!(sc.abs() < 1e-12);

        // Delta at level 2 has mean 2.0 and confidence 1.0.
        let (mean2, sc2) = score_stats(&[0.0, 0.0, 1.0]);
        assert!((mean2 - 2.0).abs() < 1e-12);
        assert!((sc2 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn scalar_head_single_and_multi_slot() {
        let head = ScalarHead {
            norm_w: vec![1.0, 1.0],
            norm_b: vec![0.0, 0.0],
            in_w: vec![1.0, -1.0, 0.5, 0.5],
            in_b: vec![0.0, 0.0],
            out_w: vec![1.0, 1.0],
            out_b: 0.0,
            hidden_size: 2,
            width: 2,
            slots: 1,
        };
        let y = head.forward_sigmoid(&[1.0, 3.0, 2.0, 2.0], 2).unwrap();
        assert_eq!(y.len(), 2);
        assert!(y.iter().all(|&v| v > 0.0 && v < 1.0));

        let qhead = ScalarHead {
            norm_w: vec![1.0, 1.0],
            norm_b: vec![0.0, 0.0],
            in_w: vec![0.5, -0.5, 0.25, 0.25],
            in_b: vec![0.0],
            out_w: vec![1.0],
            out_b: 0.0,
            hidden_size: 2,
            width: 1,
            slots: 2,
        };
        let q = qhead.forward_sigmoid(&[1.0, 3.0, 4.0, 2.0], 2).unwrap();
        assert_eq!(q.len(), 1);
        assert!(q[0] > 0.0 && q[0] < 1.0);
    }

    #[test]
    fn bbox_and_temporal_sort_endpoints() {
        let b = BboxPrediction::from_raw(&[0.8, 0.9, 0.2, 0.1], 0.75).unwrap();
        assert_eq!(
            (b.x1, b.y1, b.x2, b.y2),
            (0.2f32 as f64, 0.1f32 as f64, 0.8f32 as f64, 0.9f32 as f64)
        );
        let t = TemporalPrediction::from_raw(&[0.75, 0.25], 0.85, 8.0).unwrap();
        assert!((t.start_sec - 2.0).abs() < 1e-6);
        assert!((t.end_sec - 6.0).abs() < 1e-6);
    }
}
