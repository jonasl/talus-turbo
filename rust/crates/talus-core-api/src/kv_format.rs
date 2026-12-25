//! Canonical KV-cache storage format enum, parser, ABI mapping, and row-size formulas
//! shared across `talus-server`, `talus-cli`, `talus-mem`, and all `talus-model` engines.

/// Canonical KV-cache storage format shared across all Talus engines, CLIs, and `talus-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// Plain fp16 K/V pools.
    #[default]
    F16,
    /// No pool storage for this layer (`kv_mode != 0`: kept whole in VRAM or streamed).
    None,
    /// Int8-quantised K/V with per-64 fp16 scales.
    Int8,
    /// 4-bit quantised K and V (`q4_0`).
    Q4,
    /// Hybrid: int8 K with per-64 scales, rotated q4_0 V (`k8v4`).
    Hybrid,
    /// Randomized Hadamard Transform + RMS-scaled Gaussian Lloyd-Max 4-bit K and 4-bit V (`rht_k4v4`).
    RhtK4V4,
    /// Randomized Hadamard Transform + Lloyd-Max 4-bit K and 2-bit V (`rht_k4v2`).
    RhtK4V2,
    /// Randomized Hadamard Transform + Lloyd-Max 2-bit K and 2-bit V (`rht_k2v2`).
    RhtK2V2,
}

impl KvFormat {
    /// Valid `"kv.format"` choices accepted in `talus-server` JSON configs.
    pub const CONFIG_CHOICES: &'static [&'static str] = &[
        "auto", "fp16", "int8", "q4_0", "k8v4", "rht_k4v4", "rht_k4v2", "rht_k2v2",
    ];

    /// Parse a `--kv` / config string into the canonical [`KvFormat`].
    /// Accepts explicit names (`fp16`, `int8`, `q4_0`, `k8v4`, `rht_k4v4`, `rht_k4v2`, `rht_k2v2`)
    /// plus legacy aliases (`auto`, `f16`, `q8`, `q8_0`, `q4`, `int4`, `k4v4`, `k4v2`, `k2v2`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "auto" => Ok(Self::F16),
            "int8" | "q8" | "q8_0" => Ok(Self::Int8),
            "q4_0" | "q4" | "int4" => Ok(Self::Q4),
            "k8v4" => Ok(Self::Hybrid),
            "rht_k4v4" | "k4v4" => Ok(Self::RhtK4V4),
            "rht_k4v2" | "k4v2" => Ok(Self::RhtK4V2),
            "rht_k2v2" | "k2v2" => Ok(Self::RhtK2V2),
            other => Err(format!(
                "invalid --kv format '{other}' (expected fp16|int8|q4_0|k8v4|rht_k4v4|rht_k4v2|rht_k2v2)"
            )),
        }
    }

    /// Canonical explicit CLI / config / `INFO` name for this format.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "fp16",
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Q4 => "q4_0",
            Self::Hybrid => "k8v4",
            Self::RhtK4V4 => "rht_k4v4",
            Self::RhtK4V2 => "rht_k4v2",
            Self::RhtK2V2 => "rht_k2v2",
        }
    }

    /// Whether this format stores separate per-64 fp16 scale buffers in split-scale layouts
    /// (`inkling2` / `include/talus_kv_codec.cuh` split layout).
    pub const fn has_split_scales(self) -> bool {
        matches!(
            self,
            Self::Int8 | Self::Q4 | Self::Hybrid | Self::RhtK4V4 | Self::RhtK4V2 | Self::RhtK2V2
        )
    }

    /// Payload bytes per KV row for split-scale engines (`kv_dim = n_kv * head_dim`),
    /// excluding separate `k_scale`/`v_scale` buffers.
    pub const fn split_row_bytes(self, kv_dim: usize, is_v: bool) -> usize {
        match self {
            Self::Q4 | Self::RhtK4V4 => kv_dim / 2,
            Self::Hybrid => {
                if is_v {
                    kv_dim / 2
                } else {
                    kv_dim
                }
            }
            Self::RhtK4V2 => {
                if is_v {
                    kv_dim / 4
                } else {
                    kv_dim / 2
                }
            }
            Self::RhtK2V2 => kv_dim / 4,
            Self::Int8 => kv_dim,
            Self::F16 => kv_dim * 2,
            Self::None => 0,
        }
    }

    /// Total bytes per `(token, KV head)` row in inline-scale layouts (`nemochonk` / unified codec):
    /// - `F16`: `2 * head_dim`
    /// - `Int8`: `head_dim + 2 * (head_dim / 64)` (fp16 scale per 64 + int8 codes)
    /// - `Q4`: `18 * (head_dim / 32)` (Hadamard-rotated ggml `block_q4_0`)
    /// - `Hybrid` (`k8v4`): `Int8` K + `Q4` V
    /// - `RhtK4V4`: `head_dim / 2 + 2 * (head_dim / 64)` (fp16 RMS scale per 64 + 4-bit LM codes)
    /// - `RhtK4V2`: K `head_dim / 2 + 2 * (head_dim / 64)`, V `head_dim / 4 + 2 * (head_dim / 64)`
    /// - `RhtK2V2`: `head_dim / 4 + 2 * (head_dim / 64)`
    pub const fn inline_row_bytes(self, head_dim: usize, is_v: bool) -> usize {
        let scale_b = 2 * (head_dim / 64);
        match self {
            Self::F16 => head_dim * 2,
            Self::None => 0,
            Self::Int8 => head_dim + scale_b,
            Self::Q4 => 18 * (head_dim / 32),
            Self::Hybrid => {
                if is_v {
                    18 * (head_dim / 32)
                } else {
                    head_dim + scale_b
                }
            }
            Self::RhtK4V4 => head_dim / 2 + scale_b,
            Self::RhtK4V2 => {
                if is_v {
                    head_dim / 4 + scale_b
                } else {
                    head_dim / 2 + scale_b
                }
            }
            Self::RhtK2V2 => head_dim / 4 + scale_b,
        }
    }

    /// Canonical `TKI_KV_*` / `TKV_FMT_*` C ABI ID for `inkling2` & `talus_kv_codec.cuh`.
    pub const fn tki_abi_id(self) -> Option<i32> {
        match self {
            Self::F16 => Some(0),
            Self::Int8 => Some(1),
            Self::Q4 => Some(2),
            Self::RhtK4V4 => Some(3),
            Self::RhtK4V2 => Some(4),
            Self::RhtK2V2 => Some(5),
            Self::Hybrid | Self::None => None,
        }
    }

    /// Reverse of [`Self::tki_abi_id`].
    pub const fn from_tki_abi(id: i32) -> Self {
        match id {
            1 => Self::Int8,
            2 => Self::Q4,
            3 => Self::RhtK4V4,
            4 => Self::RhtK4V2,
            5 => Self::RhtK2V2,
            _ => Self::F16,
        }
    }

    /// Canonical `TKN_KV_*` C ABI ID for `nemochonk`.
    pub const fn tkn_abi_id(self) -> Option<u32> {
        match self {
            Self::F16 => Some(0),
            Self::Int8 => Some(1),
            Self::Q4 => Some(2),
            Self::Hybrid => Some(3),
            Self::RhtK4V4 => Some(4),
            Self::RhtK4V2 => Some(5),
            Self::RhtK2V2 => Some(6),
            Self::None => None,
        }
    }

    /// Reverse of [`Self::tkn_abi_id`].
    pub const fn from_tkn_abi(id: u32) -> Self {
        match id {
            1 => Self::Int8,
            2 => Self::Q4,
            3 => Self::Hybrid,
            4 => Self::RhtK4V4,
            5 => Self::RhtK4V2,
            6 => Self::RhtK2V2,
            _ => Self::F16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KvFormat;

    #[test]
    fn parse_roundtrip_abi_and_row_bytes() {
        for fmt in [
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::Hybrid,
            KvFormat::RhtK4V4,
            KvFormat::RhtK4V2,
            KvFormat::RhtK2V2,
        ] {
            assert_eq!(KvFormat::parse(fmt.as_str()).unwrap(), fmt);
            if let Some(id) = fmt.tki_abi_id() {
                assert_eq!(KvFormat::from_tki_abi(id), fmt);
            }
            if let Some(id) = fmt.tkn_abi_id() {
                assert_eq!(KvFormat::from_tkn_abi(id), fmt);
            }
        }
        assert_eq!(KvFormat::parse("f16").unwrap(), KvFormat::F16);
        assert_eq!(KvFormat::parse("auto").unwrap(), KvFormat::F16);
        assert_eq!(KvFormat::parse("q8_0").unwrap(), KvFormat::Int8);
        assert_eq!(KvFormat::parse("int4").unwrap(), KvFormat::Q4);
        assert_eq!(KvFormat::parse("k4v2").unwrap(), KvFormat::RhtK4V2);
        assert!(KvFormat::parse("bogus").is_err());

        // Split-scale row bytes (head_dim=128, n_kv=8 -> kv_dim=1024)
        assert_eq!(KvFormat::F16.split_row_bytes(1024, false), 2048);
        assert_eq!(KvFormat::Int8.split_row_bytes(1024, false), 1024);
        assert_eq!(KvFormat::RhtK4V4.split_row_bytes(1024, false), 512);
        assert_eq!(KvFormat::RhtK4V2.split_row_bytes(1024, false), 512);
        assert_eq!(KvFormat::RhtK4V2.split_row_bytes(1024, true), 256);
        assert_eq!(KvFormat::RhtK2V2.split_row_bytes(1024, false), 256);

        // Inline-scale row bytes (head_dim=256)
        assert_eq!(KvFormat::F16.inline_row_bytes(256, false), 512);
        assert_eq!(KvFormat::Int8.inline_row_bytes(256, false), 264);
        assert_eq!(KvFormat::Q4.inline_row_bytes(256, false), 144);
        assert_eq!(KvFormat::Hybrid.inline_row_bytes(256, false), 264);
        assert_eq!(KvFormat::Hybrid.inline_row_bytes(256, true), 144);
        assert_eq!(KvFormat::RhtK4V4.inline_row_bytes(256, false), 136);
        assert_eq!(KvFormat::RhtK4V2.inline_row_bytes(256, false), 136);
        assert_eq!(KvFormat::RhtK4V2.inline_row_bytes(256, true), 72);
        assert_eq!(KvFormat::RhtK2V2.inline_row_bytes(256, false), 72);
    }
}
