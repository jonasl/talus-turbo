//! On-demand cache eviction over the real stdio subprocess client.

use talus_server::engine::{Engine, EngineError, StdioSubprocessEngine};

#[test]
fn stdio_evict_handles_replies_and_never_loads_an_unloaded_engine() {
    let script = r#"
import sys
print("INFO cache_evict=1", flush=True)
print("READY 4096 151645", flush=True)
count = 0
for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line == "EVICT":
        count += 1
        if count == 1:
            print("EVICTED", flush=True)
        else:
            print("EVICT_BUSY", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        4096,
    )
    .expect("spawn eviction mock");
    assert!(engine.supports_cache_evict());
    assert!(engine.evict_cache().unwrap());
    assert!(!engine.evict_cache().unwrap());

    engine.unload().unwrap();
    assert!(!engine.is_loaded());
    assert!(matches!(
        engine.evict_cache(),
        Err(EngineError::EngineDied(_))
    ));
    engine.shutdown();
}

#[test]
fn stdio_evict_maps_an_unsupported_reply_without_unloading_the_engine() {
    let script = r#"
import sys
print("INFO cache_evict=1", flush=True)
print("READY 4096 151645", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line == "EVICT":
        print("EVICT_UNSUPPORTED cache eviction is not implemented", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        4096,
    )
    .expect("spawn unsupported eviction mock");
    assert!(engine.supports_cache_evict());
    assert!(matches!(
        engine.evict_cache(),
        Err(EngineError::Unsupported(_))
    ));
    assert!(
        engine.is_loaded(),
        "a refused eviction does not unload weights"
    );
    engine.unload().unwrap();
    assert!(!engine.is_loaded());
    engine.shutdown();
}
