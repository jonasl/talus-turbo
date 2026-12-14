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
