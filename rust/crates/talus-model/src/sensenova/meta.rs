//! SenseNova-Decision-4B GGUF metadata, architecture detection, and video sampling policy.

use std::collections::BTreeMap;
use std::path::Path;

use talus_core_api::{AttentionKind, CoreError, Result};
use talus_gguf::GgufFile;

/// Canonical model name required by the SenseNova-Decision HTTP API.
pub const MODEL_NAME: &str = "SenseNova-Decision";

/// Decision architecture marker stored in `<arch>.decision.type`.
pub const DECISION_TYPE: &str = "sensenova-decision";
pub const DECISION_TYPE_ALT: &str = "sensenova_decision";

/// Special token IDs from the Qwen3.5 / SenseNova-Decision-4B checkpoint.
pub const TOKEN_VISION_START: u32 = 248_053;
pub const TOKEN_VISION_END: u32 = 248_054;
pub const TOKEN_IMAGE_PAD: u32 = 248_056;
pub const TOKEN_VIDEO_PAD: u32 = 248_057;
pub const BBOX_MARKER_IDS: [u32; 4] = [248_077, 248_078, 248_079, 248_080];
pub const TEMPORAL_MARKER_IDS: [u32; 2] = [248_081, 248_082];

/// Default still-image bounds for SenseNova-Decision-4B (`64..1600` tokens at stride 32).
pub const IMAGE_MIN_TOKENS: usize = 64;
pub const IMAGE_MAX_PIXELS: usize = 1_638_400;
pub const IMAGE_MAX_TOKENS: usize = IMAGE_MAX_PIXELS / (32 * 32); // 1600

/// Official 255-entry classification codebook (`A..JT`) matching `sensenova_decision/config.json`.
pub const DEFAULT_CODEBOOK: [&str; 255] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z", "AA", "AB", "AC", "AD", "AE", "AF", "AG", "AH", "AI", "AJ",
    "AK", "AL", "AM", "AN", "AO", "AP", "AQ", "AR", "AS", "AT", "AU", "AV", "AW", "AX", "AY", "AZ",
    "BA", "BB", "BC", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BK", "BL", "BM", "BN", "BO", "BP",
    "BR", "BS", "BT", "BU", "BV", "BW", "BX", "BY", "CA", "CB", "CC", "CD", "CE", "CF", "CG", "CH",
    "CI", "CK", "CL", "CM", "CN", "CO", "CP", "CR", "CS", "CT", "CU", "CV", "CW", "CX", "CY", "DA",
    "DB", "DC", "DD", "DE", "DF", "DG", "DH", "DI", "DJ", "DK", "DL", "DM", "DN", "DO", "DP", "DR",
    "DS", "DT", "DU", "DV", "DW", "DX", "DY", "EA", "EB", "EC", "ED", "EE", "EF", "EG", "EH", "EI",
    "EK", "EL", "EM", "EN", "EO", "EP", "EQ", "ER", "ES", "ET", "EU", "EV", "EW", "EX", "EZ", "FA",
    "FB", "FC", "FD", "FE", "FF", "FG", "FH", "FI", "FK", "FL", "FM", "FN", "FO", "FP", "FR", "FS",
    "FT", "FU", "FW", "FX", "FY", "GA", "GB", "GC", "GD", "GE", "GF", "GG", "GH", "GI", "GL", "GM",
    "GN", "GO", "GP", "GR", "GS", "GT", "GU", "GV", "GW", "GX", "GY", "HA", "HB", "HC", "HD", "HE",
    "HF", "HG", "HH", "HI", "HK", "HL", "HM", "HN", "HO", "HP", "HQ", "HR", "HS", "HT", "HU", "HV",
    "HW", "HX", "HY", "HZ", "IA", "IB", "IC", "ID", "IE", "IF", "IG", "IH", "II", "IJ", "IK", "IL",
    "IM", "IN", "IO", "IP", "IQ", "IR", "IS", "IT", "IU", "IV", "IW", "IX", "IZ", "JA", "JB", "JC",
    "JD", "JE", "JI", "JJ", "JK", "JM", "JO", "JP", "JR", "JS", "JT",
];

/// Video sampling policy parsed from `<arch>.decision.video_sampling`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionVideoPolicy {
    pub duration_tiers: bool,
    pub base_frames: usize,
    pub max_frames: usize,
    pub chunk_frames: usize,
    pub max_pixels: usize,
    pub visual_tokens: usize,
    pub input_tokens: usize,
    pub base_seconds: f64,
    pub max_seconds: f64,
    pub vision_stride: usize,
}

impl Default for DecisionVideoPolicy {
    fn default() -> Self {
        Self {
            duration_tiers: true,
            base_frames: 64,
            max_frames: 8192,
            chunk_frames: 32,
            max_pixels: 131_072,
            visual_tokens: 245_760,
            input_tokens: 262_144,
            base_seconds: 180.0,
            max_seconds: 3600.0,
            vision_stride: 32,
        }
    }
}

impl DecisionVideoPolicy {
    /// Target frame count for a clip of `duration` seconds under the duration-tier policy.
    pub fn target_frames(&self, duration: f64) -> Result<usize> {
        if !duration.is_finite() || duration <= 0.0 || duration > self.max_seconds {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "video duration {duration}s is outside (0, {}s]",
                    self.max_seconds
                ),
            });
        }
        if !self.duration_tiers {
            return Ok(self.max_frames);
        }
        let mut frames = self.base_frames.max(2);
        let mut boundary = self.base_seconds;
        while duration > boundary && frames < self.max_frames {
            frames = (frames * 2).min(self.max_frames);
            boundary *= 2.0;
        }
        Ok(frames)
    }
}

/// Complete architectural and decision metadata for a SenseNova-Decision-4B GGUF.
#[derive(Clone, Debug)]
pub struct SenseNovaMeta {
    pub arch: String,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub full_attn_interval: usize,
    pub is_recurrent: Vec<bool>,
    pub attn_kind: AttentionKind,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_inner_size: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    pub has_bbox: bool,
    pub has_temporal: bool,
    pub max_text_tokens: usize,
    pub labels: Vec<String>,
    pub temperatures: BTreeMap<String, f32>,
    pub score_bias: BTreeMap<usize, Vec<f32>>,
    pub video_policy: DecisionVideoPolicy,
}

impl SenseNovaMeta {
    #[inline]
    pub fn ssm_head_dim(&self) -> usize {
        if self.ssm_dt_rank > 0 {
            self.ssm_inner_size / self.ssm_dt_rank
        } else {
            0
        }
    }

    #[inline]
    pub fn ssm_conv_dim(&self) -> usize {
        self.ssm_inner_size + 2 * self.ssm_n_group * self.ssm_state_size
    }

    #[inline]
    pub fn is_full_attn(&self, layer: usize) -> bool {
        !self.is_recurrent.get(layer).copied().unwrap_or(true)
    }

    /// Lookup calibration temperature matching `server-decision.cpp::get_temperature`.
    pub fn temperature_for(&self, kind: &str, n_options: usize, has_media: bool) -> f32 {
        if has_media {
            if let Some(&t) = self.temperatures.get("image") {
                return t;
            }
        }
        let bucket = if n_options <= 2 {
            "2"
        } else if n_options <= 5 {
            "3_5"
        } else if n_options <= 10 {
            "6_10"
        } else {
            "11"
        };
        let keyed = format!("{kind}.{bucket}");
        self.temperatures
            .get(&keyed)
            .or_else(|| self.temperatures.get(kind))
            .copied()
            .unwrap_or(1.0)
    }

    /// Parse SenseNova-Decision-4B metadata from a GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let inv = |reason: String| CoreError::InvalidArgument { reason };
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| inv("missing general.architecture".into()))?
            .to_string();
        if arch != "qwen35" {
            return Err(inv(format!(
                "SenseNova-Decision expects general.architecture=qwen35, got {arch:?}"
            )));
        }
        let dec_prefix = format!("{arch}.decision.");
        let dec_type = gguf.get_str(&format!("{dec_prefix}type")).unwrap_or("");
        if dec_type != DECISION_TYPE
            && dec_type != DECISION_TYPE_ALT
            && gguf.find_tensor("cls.output.weight").is_none()
        {
            return Err(inv(format!(
                "GGUF is not a SenseNova-Decision model ({dec_prefix}type={dec_type:?})"
            )));
        }

        let u = |k: &str, def: Option<usize>| -> Result<usize> {
            gguf.get_u64(&format!("{arch}.{k}"))
                .map(|v| v as usize)
                .or(def)
                .ok_or_else(|| inv(format!("missing {arch}.{k}")))
        };
        let f = |k: &str, def: f32| -> f32 {
            gguf.get_f64(&format!("{arch}.{k}"))
                .map(|v| v as f32)
                .unwrap_or(def)
        };

        let n_layer = u("block_count", None)?;
        let n_embd = u("embedding_length", None)?;
        let n_ff = u("feed_forward_length", None)?;
        let n_head = u("attention.head_count", None)?;
        let n_head_kv = u("attention.head_count_kv", Some(n_head))?;
        let head_dim = u("attention.key_length", Some(n_embd / n_head.max(1)))?;
        let n_rot = u("rope.dimension_count", Some(64))?;
        let n_ctx_train = u("context_length", Some(262_144))?;
        let n_vocab = gguf
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape().get(1).copied())
            .map(|v| v as usize)
            .or_else(|| {
                gguf.get_u64(&format!("{arch}.vocab_size"))
                    .map(|v| v as usize)
            })
            .unwrap_or(248_320);
        let rope_freq_base = f("rope.freq_base", 10_000_000.0);
        let rms_norm_eps = f("attention.layer_norm_rms_epsilon", 1e-6);
        let full_attn_interval = u("full_attention_interval", Some(4))?;

        let mut is_recurrent = vec![true; n_layer];
        for (i, slot) in is_recurrent.iter_mut().enumerate() {
            *slot = (i + 1) % full_attn_interval.max(1) != 0;
        }
        // SenseNova-Decision full-attention layers are bidirectional (`qwen35.attention.causal = false`).
        let causal_meta = gguf
            .get_metadata(&format!("{arch}.attention.causal"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let attn_kind = if causal_meta {
            AttentionKind::Causal
        } else {
            AttentionKind::Bidirectional
        };

        let ssm_conv_kernel = u("ssm.conv_kernel", Some(4))?;
        let ssm_state_size = u("ssm.state_size", Some(128))?;
        let ssm_inner_size = u("ssm.inner_size", Some(4096))?;
        let ssm_dt_rank = u("ssm.time_step_rank", Some(32))?;
        let ssm_n_group = u("ssm.group_count", Some(16))?;

        let has_bbox = gguf.find_tensor("decision.bbox.in.weight").is_some()
            && gguf
                .find_tensor("decision.bbox_quality.in.weight")
                .is_some();
        let has_temporal = gguf.find_tensor("decision.time.in.weight").is_some()
            && gguf
                .find_tensor("decision.time_quality.in.weight")
                .is_some();

        let max_text_tokens = gguf
            .get_str(&format!("{dec_prefix}max_text_tokens"))
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                gguf.get_u64(&format!("{dec_prefix}max_text_tokens"))
                    .map(|v| v as usize)
            })
            .unwrap_or(n_ctx_train)
            .min(n_ctx_train);

        // Read classifier labels if stored in GGUF metadata, otherwise use the official 255 codebook.
        let mut labels: Vec<String> = gguf
            .get_metadata(&format!("{arch}.classifier.output_labels"))
            .or_else(|| gguf.get_metadata(&format!("{dec_prefix}labels")))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if labels.is_empty() {
            let n_cls = gguf
                .find_tensor("cls.output.weight")
                .and_then(|t| t.shape().get(1).copied())
                .map(|v| v as usize)
                .unwrap_or(DEFAULT_CODEBOOK.len())
                .min(DEFAULT_CODEBOOK.len());
            labels = DEFAULT_CODEBOOK[..n_cls]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
        }

        // Parse optional `<arch>.decision.temperature.*` and `<arch>.decision.score_bias.<n>.<lvl>`.
        let mut temperatures = BTreeMap::new();
        let mut score_bias: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let temp_prefix = format!("{dec_prefix}temperature.");
        let bias_prefix = format!("{dec_prefix}score_bias.");
        for (k, v) in gguf.metadata() {
            if let Some(suffix) = k.strip_prefix(&temp_prefix) {
                if let Some(t) = v
                    .as_f64()
                    .map(|x| x as f32)
                    .or_else(|| v.as_str().and_then(|s| s.parse::<f32>().ok()))
                {
                    if t > 0.0 && t.is_finite() {
                        temperatures.insert(suffix.to_string(), t);
                    }
                }
            } else if let Some(suffix) = k.strip_prefix(&bias_prefix) {
                if let Some((n_s, lvl_s)) = suffix.split_once('.') {
                    if let (Ok(n), Ok(lvl)) = (n_s.parse::<usize>(), lvl_s.parse::<usize>()) {
                        if (2..=256).contains(&n) && lvl < n {
                            if let Some(b) = v
                                .as_f64()
                                .map(|x| x as f32)
                                .or_else(|| v.as_str().and_then(|s| s.parse::<f32>().ok()))
                            {
                                let entry = score_bias.entry(n).or_insert_with(|| vec![0.0; n]);
                                entry[lvl] = b;
                            }
                        }
                    }
                }
            }
        }

        let mut video_policy = DecisionVideoPolicy {
            input_tokens: n_ctx_train,
            ..DecisionVideoPolicy::default()
        };
        if let Some(raw_vs) = gguf.get_str(&format!("{dec_prefix}video_sampling")) {
            parse_video_policy_json(raw_vs, n_ctx_train, &mut video_policy);
        }

        Ok(Self {
            arch,
            n_vocab,
            n_ctx_train,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_freq_base,
            rms_norm_eps,
            full_attn_interval,
            is_recurrent,
            attn_kind,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_inner_size,
            ssm_dt_rank,
            ssm_n_group,
            has_bbox,
            has_temporal,
            max_text_tokens,
            labels,
            temperatures,
            score_bias,
            video_policy,
        })
    }
}

/// Minimal dependency-free parser for the flat JSON object in `qwen35.decision.video_sampling`.
fn parse_video_policy_json(raw: &str, n_ctx_train: usize, policy: &mut DecisionVideoPolicy) {
    let find_str = |key: &str| -> Option<String> {
        let pat = format!("\"{key}\"");
        let idx = raw.find(&pat)?;
        let rest = raw[idx + pat.len()..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        let rest = rest.strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(rest[..end].to_string())
    };
    let find_num = |key: &str| -> Option<f64> {
        let pat = format!("\"{key}\"");
        let idx = raw.find(&pat)?;
        let rest = raw[idx + pat.len()..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        let end = rest
            .find(|c: char| {
                !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+')
            })
            .unwrap_or(rest.len());
        rest[..end].parse::<f64>().ok()
    };
    if let Some(p) = find_str("video_frame_policy") {
        policy.duration_tiers = p == "duration_tiers";
    }
    if let Some(v) = find_num("video_base_frames") {
        if v >= 1.0 {
            policy.base_frames = v as usize;
        }
    }
    if let Some(v) = find_num("video_max_frames") {
        if v >= 1.0 {
            policy.max_frames = v as usize;
        }
    }
    if let Some(v) = find_num("video_processor_chunk_frames") {
        if v >= 2.0 {
            policy.chunk_frames = v as usize;
        }
    }
    if let Some(v) = find_num("video_frame_max_pixels") {
        if v >= 1024.0 {
            policy.max_pixels = v as usize;
        }
    }
    if let Some(v) = find_num("video_max_tokens") {
        if v >= 1.0 {
            policy.visual_tokens = v as usize;
        }
    }
    if let Some(v) = find_num("video_max_input_tokens") {
        if v >= 1.0 {
            policy.input_tokens = (v as usize).min(n_ctx_train);
        }
    }
    if let Some(v) = find_num("video_base_duration_seconds") {
        if v > 0.0 {
            policy.base_seconds = v;
        }
    }
    if let Some(v) = find_num("video_max_duration_seconds") {
        if v > 0.0 {
            policy.max_seconds = v;
        }
    }
}

/// Fast header probe: returns `true` when `path` is a SenseNova-Decision GGUF
/// (`general.architecture == "qwen35"` and either `qwen35.decision.type == "sensenova_decision"`
/// or `cls.output.weight` + `decision.bbox.in.weight` are present).
pub fn is_sensenova_decision_model(path: &Path) -> bool {
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    if gguf.get_str("general.architecture") != Some("qwen35") {
        return false;
    }
    if matches!(
        gguf.get_str("qwen35.decision.type"),
        Some(DECISION_TYPE | DECISION_TYPE_ALT)
    ) {
        return true;
    }
    gguf.find_tensor("cls.output.weight").is_some()
        && gguf.find_tensor("decision.bbox.in.weight").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_tiers_double_per_tier_and_cap() {
        let p = DecisionVideoPolicy::default();
        assert_eq!(p.target_frames(8.0).unwrap(), 64);
        assert_eq!(p.target_frames(180.0).unwrap(), 64);
        assert_eq!(p.target_frames(181.0).unwrap(), 128);
        assert_eq!(p.target_frames(361.0).unwrap(), 256);
        assert_eq!(p.target_frames(3600.0).unwrap(), 2048);
        assert!(p.target_frames(3601.0).is_err());
        assert!(p.target_frames(0.0).is_err());
    }

    #[test]
    fn default_codebook_has_255_unique_entries() {
        let mut set = std::collections::BTreeSet::new();
        for code in DEFAULT_CODEBOOK {
            assert!(set.insert(code), "duplicate code {code}");
        }
        assert_eq!(set.len(), 255);
        assert_eq!(DEFAULT_CODEBOOK[0], "A");
        assert_eq!(DEFAULT_CODEBOOK[254], "JT");
    }
}
