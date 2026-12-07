//! Integration tests for #879 1-shot `NonFinite` retry in `StdioSubprocessEngine`.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use talus_server::engine::{
    Engine, EngineError, GenerateRequest, SamplingParams, StdioSubprocessEngine,
};

fn make_req(prompt_len: usize, max_new: usize) -> GenerateRequest {
    GenerateRequest {
        prompt_ids: (1..=prompt_len as u32).collect(),
        max_new_tokens: max_new,
        sampling: SamplingParams::default(),
        stop_tokens: Vec::new(),
        stop_strings: Vec::new(),
        embeddings: None,
        img_keys: None,
        raw_frame: None,
        lens: Vec::new(),
        img_px: None,
        vid_keys: None,
        vid_frames: None,
        vid_pad: None,
    }
}

#[test]
fn solo_nonfinite_before_first_token_retries_once_and_succeeds() {
    let script = r#"
import sys
print("READY 8192 151645", flush=True)
attempt = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        attempt += 1
        if attempt == 1:
            print("DONE 0 8 10.0 0.0 nonfinite 0 0 0", flush=True)
        else:
            print("T 42", flush=True)
            print("T 151645", flush=True)
            print("DONE 2 8 12.0 3.0 stop 0 0 0", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        8192,
    )
    .expect("spawn solo mock");

    let mut toks = Vec::new();
    let timings = engine
        .generate_with_logprobs(
            &make_req(8, 8),
            Arc::new(AtomicBool::new(false)),
            &mut |t, _| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("retry after solo nonfinite should succeed");

    assert_eq!(toks, vec![42]);
    assert_eq!(timings.stop_token_id, Some(151645));
    assert_eq!(timings.finish_reason, "stop");
    assert_eq!(timings.predicted_n, 2);
    engine.shutdown();
}

#[test]
fn slot_prefill_nonfinite_before_first_token_retries_once_and_succeeds() {
    let script = r#"
import sys
print("INFO batch_slots=2 slot_cache=1 slot_prefill=1", flush=True)
print("READY 8192 151645", flush=True)
attempt = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("BPREFILL "):
        parts = line.split()
        slot = int(parts[1])
        attempt += 1
        print(f"BPRESUME {slot} 0", flush=True)
        if attempt == 1:
            print(f"BPDONE {slot} 1100 10.0 0.0 nonfinite 0 1100", flush=True)
            print(f"BPADMIT {slot} 0", flush=True)
        else:
            print(f"BPT {slot} 77", flush=True)
            print(f"BPDONE {slot} 1100 11.0 1.5 stop 0 1100", flush=True)
            print(f"BPADMIT {slot} 0", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        8192,
    )
    .expect("spawn slot_prefill mock");

    let mut toks = Vec::new();
    let timings = engine
        .generate_with_logprobs(
            &make_req(1100, 8),
            Arc::new(AtomicBool::new(false)),
            &mut |t, _| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("retry after BPDONE nonfinite should succeed");

    assert_eq!(toks, vec![77]);
    assert_eq!(timings.finish_reason, "stop");
    engine.shutdown();
}

#[test]
fn nonfinite_twice_in_a_row_fails_after_one_retry() {
    let script = r#"
import sys
print("INFO batch_slots=1 slot_cache=1 slot_prefill=1", flush=True)
print("READY 8192 151645", flush=True)
attempts = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("BPREFILL "):
        slot = int(line.split()[1])
        attempts += 1
        print(f"BPRESUME {slot} 0", flush=True)
        if attempts <= 2:
            print(f"BPDONE {slot} 1100 10.0 0.0 nonfinite 0 1100", flush=True)
            print(f"BPADMIT {slot} 0", flush=True)
        else:
            # Must never be reached: only 1 retry is allowed.
            print(f"BPT {slot} 99", flush=True)
            print(f"BPDONE {slot} 1100 10.0 1.0 stop 0 1100", flush=True)
            print(f"BPADMIT {slot} 0", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        8192,
    )
    .expect("spawn double-nonfinite mock");

    let mut toks = Vec::new();
    let err = engine
        .generate_with_logprobs(
            &make_req(1100, 8),
            Arc::new(AtomicBool::new(false)),
            &mut |t, _| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .unwrap_err();

    assert!(matches!(err, EngineError::NonFinite(_)), "{err:?}");
    assert!(toks.is_empty());
    engine.shutdown();
}

#[test]
fn nonfinite_after_emitting_token_does_not_retry() {
    let script = r#"
import sys
print("READY 8192 151645", flush=True)
attempt = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        attempt += 1
        if attempt == 1:
            print("T 11", flush=True)
            print("DONE 1 8 10.0 1.0 nonfinite 0 0 0", flush=True)
        else:
            # Must never be reached: token 11 was already emitted to the caller.
            print("T 22", flush=True)
            print("DONE 1 8 10.0 1.0 stop 0 0 0", flush=True)
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        8192,
    )
    .expect("spawn mid-decode nonfinite mock");

    let mut toks = Vec::new();
    let err = engine
        .generate_with_logprobs(
            &make_req(8, 8),
            Arc::new(AtomicBool::new(false)),
            &mut |t, _| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .unwrap_err();

    assert!(matches!(err, EngineError::NonFinite(_)), "{err:?}");
    assert_eq!(toks, vec![11]);
    engine.shutdown();
}
