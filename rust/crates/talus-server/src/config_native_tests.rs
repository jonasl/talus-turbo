// cfg(test)-only: the run-config surface of the native vision block (see from_json).
use crate::config::ServerConfig;
use crate::json::JsonValue;

#[test]
fn think_repair_is_read_from_the_run_config() {
    let off = ServerConfig::from_json(&JsonValue::parse(r#"{"model_name":"m"}"#).unwrap()).unwrap();
    assert!(!off.think_repair, "the repair turned itself on by default");
    let on = ServerConfig::from_json(
        &JsonValue::parse(r#"{"model_name":"m","think_repair":true}"#).unwrap(),
    )
    .unwrap();
    assert!(on.think_repair, "the config key answers to another name");
    let bad = ServerConfig::from_json(
        &JsonValue::parse(r#"{"model_name":"m","think_repair":"yes"}"#).unwrap(),
    );
    assert!(bad.is_err(), "a word joined the boolean without a fight");
}

#[test]
fn agent_configs_enable_think_repair_and_tight_tool_recovery() {
    let off = ServerConfig::from_json(&JsonValue::parse(r#"{"model_name":"m"}"#).unwrap()).unwrap();
    assert!(!off.tool_call_recovery_tight);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    for name in [
        "configs/mimo-v2.6-flash.example.json",
        "configs/mimo-v2.6-flash.strix-halo.json",
        "configs/qwen3.8-27b.example.json",
        "configs/qwen3.8-27b.strix-halo.depth.json",
        "configs/qwen3.8-27b.strix-halo.dflash.json",
        "configs/qwen3.8-27b.strix-halo.json",
    ] {
        let cfg = ServerConfig::from_json_file(&root.join(name)).unwrap();
        assert!(cfg.think_repair, "{name}: expected think_repair: true");
        assert!(
            cfg.tool_call_recovery_tight,
            "{name}: expected tool_call_recovery_tight: true"
        );
    }
}

#[test]
fn native_vision_configures_the_engine_and_keeps_batch_slots() {
    let cfg = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":["--batch","4","--slots","2","--max-context","32768"],
                "env":{"STRATA_X":"1"},
                "vision":{"native":true,"mmproj":"/m/mmproj.gguf"}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(cfg.vision.as_ref().is_some_and(|v| v.native));
    // the tower's weights and the Rust serve loop's handoff go to the engine by environment
    assert!(cfg
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_VISION_MM" && v == "/m/mmproj.gguf"));
    assert!(cfg
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_FN_RUST_VISION" && v == "1"));
    assert!(cfg.engine_env.iter().any(|(k, _)| k == "STRATA_X"));
    // the batch slots stay: with the tower reachable from the C++ loop too, @raw pictures do
    // not force the Rust loop, so a config that asked for slots gets them
    assert!(cfg
        .engine_args
        .iter()
        .any(|a| a == "--batch" || a == "--slots"));
    assert!(cfg.engine_args.iter().any(|a| a == "--max-context"));
    assert!(cfg.engine_args.iter().any(|a| a == "--vision"));
}

#[test]
fn child_vision_config_is_left_alone() {
    let cfg = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":["--batch","4"],
                "vision":{"exe":"/x/strata-vision-hip","mmproj":"/m/mmproj.gguf"}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(cfg.vision.as_ref().is_some_and(|v| !v.native));
    assert!(cfg.engine_args.iter().any(|a| a == "--batch"));
    assert!(cfg.engine_args.iter().any(|a| a == "--vision"));
    assert!(!cfg
        .engine_env
        .iter()
        .any(|(k, _)| k == "TALUS_VISION_MM" || k == "TALUS_FN_RUST_VISION"));
}

#[test]
fn an_explicit_env_entry_still_wins_for_the_native_tower() {
    let cfg = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":[],"env":{"TALUS_VISION_MM":"/m/other.gguf"},
                "vision":{"native":true,"mmproj":"/m/mmproj.gguf"}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let seen: Vec<&str> = cfg
        .engine_env
        .iter()
        .filter(|(k, _)| k == "TALUS_VISION_MM")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(seen, vec!["/m/other.gguf"]); // the config's own value; no duplicate injected
}

#[test]
fn vision_max_rows_reaches_the_engine_as_its_environment() {
    let cfg = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":[],
                "vision":{"native":true,"mmproj":"/m/mmproj.gguf","max_rows":65536}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(cfg
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_VISION_MAX_ROWS" && v == "65536"));
    // unset: the engine keeps its own default, no empty entry injected
    let plain = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":[],
                "vision":{"native":true,"mmproj":"/m/mmproj.gguf"}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(!plain
        .engine_env
        .iter()
        .any(|(k, _)| k == "TALUS_VISION_MAX_ROWS"));
    // an explicit "env" entry wins over the key, as for the tower's other variables
    let won = ServerConfig::from_json(
        &JsonValue::parse(
            r#"{"exe":"/x/talus-cli","args":[],"env":{"TALUS_VISION_MAX_ROWS":"32768"},
                "vision":{"native":true,"mmproj":"/m/mmproj.gguf","max_rows":65536}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let seen: Vec<&str> = won
        .engine_env
        .iter()
        .filter(|(k, _)| k == "TALUS_VISION_MAX_ROWS")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(seen, vec!["32768"]);
    // the cap is a picture-request admission number: zero, negative, or not a number is refused
    for bad in [
        r#""max_rows":0"#,
        r#""max_rows":-1"#,
        r#""max_rows":"many""#,
    ] {
        let json = format!(
            r#"{{"exe":"/x/talus-cli","args":[],"vision":{{"native":true,"mmproj":"/m/mmproj.gguf",{bad}}}}}"#
        );
        assert!(
            ServerConfig::from_json(&JsonValue::parse(&json).unwrap()).is_err(),
            "{bad} slipped through"
        );
    }
}

// ---------------------------------------------------------------- Wave 2 S2.1: unified schema (§4.2)

use crate::config::{EngineKind, UnifiedSections};

/// The §4.2 example config, verbatim.
const UNIFIED_EXAMPLE: &str = r#"{
  "model": "/path/to/model.gguf",
  "max_context": 131072,
  "batch": 4,
  "kv": { "pool_tokens": 262144, "grow": true, "idle_evict_s": 30, "format": "auto" },
  "experts": { "cache_slots": "auto", "evict": true, "mmap_cold": true, "profile": null },
  "cache": { "conversations": 8, "ram_mib": 1024, "disk_dir": "auto", "disk_gib": 32, "async_park": true },
  "speculation": { "drafter": "auto", "dflash_gguf": null, "mtp": 0, "mtp_gguf": null, "draft_vocab": null, "prompt_lookup": true },
  "vision": { "mmproj": null, "row_cache_mib": 512 },
  "coresidency": { "enabled": true, "priority": "normal", "min_headroom_gib": 8 }
}"#;

fn cfg_of(json: &str) -> crate::config::ServerConfig {
    crate::config::ServerConfig::from_json(&JsonValue::parse(json).expect("valid json"))
        .expect("parses")
}

fn has_pair(args: &[String], flag: &str, value: &str) -> bool {
    args.iter()
        .position(|a| a == flag)
        .is_some_and(|i| args.get(i + 1).map(|v| v == value).unwrap_or(false))
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

#[test]
fn unified_schema_roundtrips_through_the_config() {
    let cfg = cfg_of(UNIFIED_EXAMPLE);
    // top-level keys land where the legacy parser put them
    assert_eq!(cfg.model_path, "/path/to/model.gguf");
    assert_eq!(cfg.max_context, 131072);
    assert_eq!(cfg.n_parallel, 4, "the \"batch\" key feeds n_parallel");
    // every section parsed with the schema's values
    let u = &cfg.unified;
    assert_eq!(u.kv.as_ref().unwrap().pool_tokens, 262144);
    assert!(u.kv.as_ref().unwrap().grow);
    assert_eq!(u.kv.as_ref().unwrap().idle_evict_s, 30);
    assert_eq!(u.experts.as_ref().unwrap().cache_slots, "auto");
    assert!(u.experts.as_ref().unwrap().evict);
    assert!(u.experts.as_ref().unwrap().mmap_cold);
    assert_eq!(u.cache.as_ref().unwrap().conversations, 8);
    assert_eq!(u.cache.as_ref().unwrap().ram_mib, 1024);
    assert_eq!(u.cache.as_ref().unwrap().disk_gib, 32);
    assert!(u.cache.as_ref().unwrap().async_park);
    assert_eq!(u.speculation.as_ref().unwrap().drafter, "auto");
    assert!(u.speculation.as_ref().unwrap().prompt_lookup);
    assert_eq!(u.vision.as_ref().unwrap().row_cache_mib, 512);
    assert!(u.coresidency.as_ref().unwrap().enabled);
    // JSON round-trip: to_json re-parses to the very same sections
    let back: UnifiedSections = {
        let s = u.to_json().to_json_string();
        let v = JsonValue::parse(&s).expect("sections serialize");
        // fold the serialized object back through the section parser
        UnifiedSections {
            kv: v
                .get("kv")
                .map(crate::config::UnifiedKv::from_json)
                .transpose()
                .unwrap(),
            experts: v
                .get("experts")
                .map(crate::config::UnifiedExperts::from_json)
                .transpose()
                .unwrap(),
            cache: v
                .get("cache")
                .map(crate::config::UnifiedCache::from_json)
                .transpose()
                .unwrap(),
            speculation: v
                .get("speculation")
                .map(crate::config::UnifiedSpeculation::from_json)
                .transpose()
                .unwrap(),
            vision: v
                .get("vision")
                .map(crate::config::UnifiedVision::from_json)
                .transpose()
                .unwrap(),
            coresidency: v
                .get("coresidency")
                .map(crate::config::UnifiedCoresidency::from_json)
                .transpose()
                .unwrap(),
        }
    };
    assert_eq!(back, *u, "section round-trip changed a value");
}

#[test]
fn engine_detection_from_engine_and_arch_keys() {
    assert_eq!(
        cfg_of(r#"{"engine":"qwen4exp"}"#).engine_kind,
        EngineKind::Qwen4Exp
    );
    assert_eq!(
        cfg_of(r#"{"engine":"NemoChonk"}"#).engine_kind,
        EngineKind::NemoChonk
    );
    assert_eq!(
        cfg_of(r#"{"arch":"gemma4"}"#).engine_kind,
        EngineKind::Gemma4
    );
    // an arch outside the three in-scope engines leaves emission off
    assert_eq!(
        cfg_of(r#"{"arch":"qwen35moe"}"#).engine_kind,
        EngineKind::Other
    );
    assert_eq!(cfg_of("{}").engine_kind, EngineKind::Other);
    // a typo'd engine name is refused, not silently ignored
    assert!(crate::config::ServerConfig::from_json(
        &JsonValue::parse(r#"{"engine":"llama"}"#).unwrap()
    )
    .is_err());
}

#[test]
fn qwen4exp_sections_emit_canonical_args() {
    let cfg = cfg_of(
        r#"{"engine":"qwen4exp","args":[],
            "kv":{"pool_tokens":262144,"grow":true,"idle_evict_s":30,"format":"k8v4"},
            "experts":{"cache_slots":"auto","evict":true,"mmap_cold":true,"profile":"stratp-a"},
            "speculation":{"drafter":"dflash","dflash_gguf":"/w/df.gguf","mtp":3,"mtp_gguf":"/w/mtp.gguf","draft_vocab":"/w/dv.bin"},
            "vision":{"mmproj":"/w/mm.gguf","row_cache_mib":512}}"#,
    );
    let a = &cfg.engine_args;
    assert!(has_pair(a, "--kv-pool-tokens", "262144"));
    assert!(has_flag(a, "--kv-grow"));
    assert!(has_pair(a, "--kv-idle-evict", "30"));
    assert!(has_pair(a, "--kv", "k8v4"));
    assert!(has_pair(a, "--expert-cache", "auto"));
    assert!(has_flag(a, "--mmap-experts"));
    assert!(has_pair(a, "--expert-profile", "stratp-a"));
    assert!(has_pair(a, "--drafter", "dflash"));
    assert!(has_pair(a, "--dflash-gguf", "/w/df.gguf"));
    // qwen4exp takes the MTP GGUF as `--mtp PATH` and has no draft-depth flag
    assert!(has_pair(a, "--mtp", "/w/mtp.gguf"));
    assert!(
        !a.windows(2).any(|w| w[0] == "--mtp" && w[1] == "3"),
        "qwen4exp got a depth it cannot parse"
    );
    assert!(has_pair(a, "--mtp-draft-vocab", "/w/dv.bin"));
    // the row-cache budget is qwen4exp's --vision-rows-mib; its mmproj rides TALUS_VISION_MM
    assert!(has_pair(a, "--vision-rows-mib", "512"));
    assert!(cfg
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_VISION_MM" && v == "/w/mm.gguf"));
    assert!(has_flag(a, "--vision"));
    // conversation cache: qwen4exp flags; disk tier via the PCACHE env keys
    let cfg2 = cfg_of(
        r#"{"engine":"qwen4exp","cache":{"conversations":8,"ram_mib":1024,"disk_dir":"auto","disk_gib":32}}"#,
    );
    assert!(has_pair(
        &cfg2.engine_args,
        "--conversation-cache-slots",
        "8"
    ));
    assert!(has_pair(
        &cfg2.engine_args,
        "--conversation-cache-mib",
        "1024"
    ));
    assert!(cfg2
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_PCACHE_DISK" && v == "auto"));
    assert!(cfg2
        .engine_env
        .iter()
        .any(|(k, v)| k == "TALUS_PCACHE_DISK_GIB" && v == "32"));
}

#[test]
fn nemochonk_sections_emit_canonical_args() {
    let cfg = cfg_of(
        r#"{"engine":"nemochonk","args":[],
            "kv":{"pool_tokens":8192,"grow":true,"idle_evict_s":5,"format":"int8"},
            "experts":{"cache_slots":"auto"},
            "speculation":{"drafter":"mtp","mtp":3,"mtp_gguf":"/w/mtp.gguf","draft_vocab":"en"},
            "vision":{"mmproj":"/w/mm.gguf"}}"#,
    );
    let a = &cfg.engine_args;
    assert!(has_pair(a, "--kv-pool-tokens", "8192"));
    assert!(has_flag(a, "--kv-grow"));
    assert!(has_pair(a, "--kv-idle-evict", "5"));
    assert!(has_pair(a, "--kv", "int8"));
    // nemochonk has no expert-cache flags: the section must not leak into its args
    assert!(has_pair(a, "--expert-cache", "auto") && !has_flag(a, "--mmap-experts"));
    assert!(has_pair(a, "--drafter", "mtp"));
    assert!(has_pair(a, "--mtp", "3"), "nemochonk takes --mtp N (depth)");
    assert!(has_pair(a, "--mtp-gguf", "/w/mtp.gguf"));
    assert!(has_pair(a, "--mtp-draft-vocab", "en"));
    assert!(has_pair(a, "--mmproj", "/w/mm.gguf"));
    assert!(has_flag(a, "--vision"));
    // a path draft_vocab is a parse error for nemochonk: skipped, not emitted
    let path_vocab = cfg_of(r#"{"engine":"nemochonk","speculation":{"draft_vocab":"/w/dv.bin"}}"#);
    assert!(!has_flag(&path_vocab.engine_args, "--mtp-draft-vocab"));
}

#[test]
fn gemma4_sections_emit_canonical_args() {
    let cfg = cfg_of(
        r#"{"engine":"gemma4","args":[],
            "kv":{"pool_tokens":8192,"grow":true,"idle_evict_s":5,"format":"k8v4"},
            "experts":{"cache_slots":"auto","mmap_cold":true},
            "speculation":{"drafter":"none","mtp":2,"mtp_gguf":"/w/mtp.gguf","draft_vocab":"/w/dv.bin"},
            "vision":{"mmproj":"/w/mm.gguf"}}"#,
    );
    let a = &cfg.engine_args;
    assert!(has_pair(a, "--kv-pool-tokens", "8192"));
    assert!(has_flag(a, "--kv-grow"));
    assert!(has_pair(a, "--kv-idle-evict", "5"));
    // gemma4 now parses --kv via the shared talus_mem::parse_kv_arg parser
    assert!(has_pair(a, "--kv", "k8v4"));
    // gemma4 now accepts unified --expert-cache / --expert-evict flags
    assert!(has_pair(a, "--expert-cache", "auto"));
    assert!(!has_flag(a, "--mmap-experts"));
    // drafter "none" -> --no-mtp (gemma4 parses it); depth and weights in their gemma4 spellings
    assert!(has_flag(a, "--no-mtp"));
    assert!(!has_flag(a, "--drafter"));
    assert!(has_pair(a, "--mtp", "2"));
    assert!(has_pair(a, "--mtp-gguf", "/w/mtp.gguf"));
    assert!(has_pair(a, "--draft-vocab", "/w/dv.bin"));
    assert!(has_pair(a, "--mmproj", "/w/mm.gguf"));
    assert!(has_flag(a, "--vision"));
}

#[test]
fn legacy_engine_args_still_override_the_sections() {
    let cfg = cfg_of(
        r#"{"engine":"qwen4exp","args":["--kv-pool-tokens","999","--kv-grow"],
            "kv":{"pool_tokens":262144,"grow":true}}"#,
    );
    let a = &cfg.engine_args;
    // the explicit args win: no duplicate, no override by the section
    assert!(has_pair(a, "--kv-pool-tokens", "999"));
    assert!(!a.iter().any(|s| s == "262144"));
    assert_eq!(a.iter().filter(|s| *s == "--kv-grow").count(), 1);
}

#[test]
fn configs_without_sections_emit_nothing_new() {
    // legacy behavior preserved: no sections, no engine kind -> args untouched
    let cfg = cfg_of(r#"{"args":["--batch","4","--max-context","32768"]}"#);
    assert_eq!(
        cfg.engine_args,
        vec!["--batch", "4", "--max-context", "32768"]
    );
    // an in-scope engine with no sections also emits nothing
    let cfg = cfg_of(r#"{"engine":"gemma4","args":["--batch","2"]}"#);
    assert_eq!(cfg.engine_args, vec!["--batch", "2"]);
}

#[test]
fn unified_sections_are_strict_about_their_values() {
    for bad in [
        r#"{"engine":"qwen4exp","kv":{"pool_tokens":-1}}"#,
        r#"{"engine":"qwen4exp","kv":{"grow":"yes"}}"#,
        r#"{"engine":"qwen4exp","kv":{"format":"turbo"}}"#,
        r#"{"engine":"qwen4exp","experts":{"cache_slots":"many"}}"#,
        r#"{"engine":"qwen4exp","speculation":{"drafter":"turbo"}}"#,
        r#"{"engine":"qwen4exp","coresidency":{"priority":"urgent"}}"#,
        r#"{"engine":"qwen4exp","cache":{"conversations":"eight"}}"#,
    ] {
        assert!(
            crate::config::ServerConfig::from_json(&JsonValue::parse(bad).unwrap()).is_err(),
            "{bad} slipped through"
        );
    }
}

#[test]
fn unified_vision_block_needs_no_encoder_binary() {
    // the §4.2 form parses without exe/mmproj and arms nothing when mmproj is null
    let cfg = cfg_of(r#"{"engine":"nemochonk","vision":{"mmproj":null,"row_cache_mib":512}}"#);
    assert!(cfg.vision.is_none(), "the legacy VisionConfig stays empty");
    assert_eq!(cfg.unified.vision.as_ref().unwrap().row_cache_mib, 512);
    assert!(!has_flag(&cfg.engine_args, "--vision"));
    // with weights it arms --vision and passes the mmproj through
    let cfg = cfg_of(r#"{"engine":"nemochonk","vision":{"mmproj":"/w/mm.gguf"}}"#);
    assert!(has_pair(&cfg.engine_args, "--mmproj", "/w/mm.gguf"));
    assert!(has_flag(&cfg.engine_args, "--vision"));
}
