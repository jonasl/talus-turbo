//! Host-only tests of the conversation state: policies, buffers, and save / restore / file round trips through a
//! fake device whose "device" buffers are host memory.

use super::file::*;
use super::*;

unsafe extern "C" fn fake_layout(ctx: *mut TkQwen4ExpServeCtx, out: *mut P5Layout) -> i32 {
    *out = *(ctx as *const P5Layout);
    0
}
unsafe extern "C" fn fake_copy(
    dst: *mut u8,
    src: *const u8,
    n: usize,
    _e: *mut c_char,
    _c: usize,
) -> i32 {
    std::ptr::copy_nonoverlapping(src, dst, n);
    0
}
unsafe extern "C" fn fake_sync(_e: *mut c_char, _c: usize) -> i32 {
    0
}
unsafe extern "C" fn fake_res(
    _c: *mut TkQwen4ExpServeCtx,
    _w: i32,
    _u: i64,
    _e: *mut c_char,
    _n: usize,
) -> i32 {
    0
}
unsafe extern "C" fn fake_prev(_c: *mut TkQwen4ExpServeCtx, _a: i32, _b: i32) {}
unsafe extern "C" fn fake_layout_slot(
    _c: *mut TkQwen4ExpServeCtx,
    _lane: i32,
    _out: *mut P5Layout,
) -> i32 {
    -1
}
unsafe extern "C" fn fake_res_slot(
    _c: *mut TkQwen4ExpServeCtx,
    _lane: i32,
    _w: i32,
    _u: i64,
    _e: *mut c_char,
    _n: usize,
) -> i32 {
    -1
}
unsafe extern "C" fn fake_prev_slot(_c: *mut TkQwen4ExpServeCtx, _lane: i32, _a: i32, _b: i32) {}

/// A small session: 2 GDN layers, 2 QSA layers, int8 K/V, everything in host vectors.
struct Fake {
    _bufs: Vec<Vec<u8>>,
    layout: Box<P5Layout>,
}

impl Fake {
    fn new(seed: u8) -> Self {
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let mut alloc = |n: usize, k: u8| -> *mut u8 {
            let mut v: Vec<u8> = (0..n)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(k))
                .collect();
            let p = v.as_mut_ptr();
            bufs.push(v);
            p
        };
        let mut l = P5Layout {
            geometry: [64, 4, 2, 4, 1, 2, 4, 32, 8, 2, 1, 64, 1, 16, 4, 4, 8, 16],
            layer_lo: 0,
            layer_hi: 4,
            n_gdn_layers: 2,
            n_qsa_layers: 2,
            gdn_alloc: 2,
            qsa_ord0: 0,
            qsa_alloc: 2,
            max_cells: 256,
            ssm_state_size: 4,
            ssm_v_heads: 2,
            ssm_conv_channels: 32,
            ssm_d_conv: 4,
            idx_key_dim: 16,
            n_head_kv: 1,
            head_dim: 64,
            ng_hist: 2,
            ng_hc_dim: 8,
            idx_block: 4,
            page_size: 16,
            kv_q4_bytes_per_head: 36,
            has_draft: 1,
            n_qsa: 2,
            ..Default::default()
        };
        let z = session_sizes(&l).unwrap();
        l.gdn_state = alloc(z.gdn, seed);
        l.ple_hist = alloc(z.ple, seed + 1);
        let mk = |alloc: &mut dyn FnMut(usize, u8) -> *mut u8, k: u8, index: bool| {
            let cells = 256usize;
            let mut st = P5Qsa {
                max_cells: 256,
                n_pages: 16,
                n_slots: 16,
                idx_pooled_rows: if index { 66 } else { 2 },
                kv_mode: 0,
                kv_format: 1,
                kv_int8: 1,
                ..Default::default()
            };
            st.pools[0] = alloc(cells * 64, k);
            st.pools[1] = alloc(cells * 64, k + 1);
            st.pools[2] = alloc(cells * 2, k + 2);
            st.pools[3] = alloc(cells * 2, k + 3);
            st.pools[4] = alloc(66 * 16 * 4, k + 4);
            st.idx_pooled = st.pools[4];
            st.idx_tail = alloc(3 * 16 * 4, k + 5);
            st.idx_dead = alloc(16 * 4, k + 6);
            st.idx_block_pos = alloc(4, k + 7);
            st
        };
        l.qsa[0] = mk(&mut alloc, seed + 10, true);
        l.qsa[1] = mk(&mut alloc, seed + 20, true);
        l.draft = mk(&mut alloc, seed + 30, false);
        Self {
            _bufs: bufs,
            layout: Box::new(l),
        }
    }
    fn dev(&self) -> P5Device {
        P5Device {
            ctx: (&*self.layout as *const P5Layout) as *mut TkQwen4ExpServeCtx,
            layout: fake_layout,
            copy: fake_copy,
            sync: fake_sync,
            kv_residency: fake_res,
            set_ple_prev: fake_prev,
            lane: -1,
            layout_slot: fake_layout_slot,
            kv_residency_slot: fake_res_slot,
            set_ple_prev_slot: fake_prev_slot,
        }
    }
}

#[test]
fn eviction_victim_matches_conv_cache() {
    // plain: root pinned, least recent of the rest
    assert_eq!(eviction_victim(&[1, 5, 3, 4], 3, None, None), 2);
    // cap < 2: the oldest (index 0) leaves
    assert_eq!(eviction_victim(&[1, 5, 3], 1, None, None), 0);
    // a stale tail (not the newest) leaves first
    assert_eq!(
        eviction_victim(&[1, 5, 3, 9], 3, Some(&[false, true, false, false]), None),
        1
    );
    // the newest tail stays
    assert_eq!(
        eviction_victim(&[1, 5, 3, 9], 3, Some(&[false, false, false, true]), None),
        2
    );
    // pins: never the pinned one
    assert_eq!(
        eviction_victim(
            &[1, 2, 3, 9],
            3,
            Some(&[false; 4]),
            Some(&[false, true, false, false])
        ),
        2
    );
    // all pinned: the oldest non-root
    assert_eq!(
        eviction_victim(&[1, 4, 3], 2, Some(&[false; 3]), Some(&[true, true, true])),
        2
    );
}

#[test]
fn conv_buffer_segments_and_visit() {
    let mut b = ConvBuffer::default();
    b.resize(ConvBuffer::SEGMENT + 10);
    assert_eq!(b.size(), ConvBuffer::SEGMENT + 10);
    let mut seen = 0;
    assert!(b.visit_mut(5, ConvBuffer::SEGMENT, |p, at| {
        for (i, x) in p.iter_mut().enumerate() {
            *x = ((at + i) % 251) as u8;
        }
        seen += p.len();
        true
    }));
    assert_eq!(seen, ConvBuffer::SEGMENT);
    let mut chk = true;
    b.visit(5, ConvBuffer::SEGMENT, |p, at| {
        chk &= p
            .iter()
            .enumerate()
            .all(|(i, &x)| x == ((at + i) % 251) as u8);
        true
    });
    assert!(chk);
    b.resize(3);
    assert_eq!(b.size(), 3);
    assert!(!b.visit(2, 2, |_, _| true));
    assert!(b.allocation_peak(1 << 20) >= 1 << 20);
}

#[test]
fn checkpoint_save_restore_round_trip() {
    let a = Fake::new(1);
    let b = Fake::new(77);
    let (da, db) = (a.dev(), b.dev());
    let mut c = Checkpoint {
        ids: (0..21).collect(),
        ..Default::default()
    };
    checkpoint_save(&mut c, &da, &a.layout).unwrap();
    checkpoint_validate(&c, &a.layout).unwrap();
    checkpoint_restore(&c, &db, &b.layout).unwrap();
    let mut c2 = Checkpoint {
        ids: c.ids.clone(),
        ..Default::default()
    };
    checkpoint_save(&mut c2, &db, &b.layout).unwrap();
    assert_eq!(c.gdn, c2.gdn);
    assert_eq!(c.tails, c2.tails);
    assert_eq!(c.dead, c2.dead);
    let bad = Checkpoint {
        gdn: vec![0; 3],
        ..c.clone()
    };
    assert!(checkpoint_validate(&bad, &a.layout).is_err());
}

#[test]
fn snapshot_and_session_file_round_trip() {
    let a = Fake::new(3);
    let da = a.dev();
    let live: Vec<i32> = (0..40).collect();
    let mut ck = Checkpoint {
        ids: live[..20].to_vec(),
        used: 7,
        ..Default::default()
    };
    checkpoint_save(&mut ck, &da, &a.layout).unwrap();
    let checks = vec![ck];
    let view = ConvView {
        ids: &live,
        images: &[],
        checkpoints: &checks,
        cvec: true,
    };
    let mut reused = 0usize;
    let img = snapshot_save(
        &view,
        &a.layout,
        &da,
        Some(&a.layout.draft),
        KvReuse::default(),
        &mut reused,
    )
    .unwrap();
    snapshot_validate(&img, &a.layout, Some(&a.layout.draft)).unwrap();
    let est = snapshot_bytes(&view, &a.layout, Some(&a.layout.draft)).unwrap();
    assert!(est > 0);

    let dir = std::env::temp_dir().join(format!("p5-sess-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let id = SessionFileIdentity {
        model: 11,
        config: 22,
    };
    // from an in-memory image and from device sources: the same bytes
    let p1 = dir.join("a.bin");
    let mut st = SessionStatus::default();
    let n1 = session_file_write(
        p1.to_str().unwrap(),
        &img,
        None,
        &id,
        Default::default(),
        &mut st,
    )
    .unwrap();
    let (meta, mut src) = snapshot_sources(&view, &a.layout, &da).unwrap();
    let p2 = dir.join("b.bin");
    let n2 = session_file_write(
        p2.to_str().unwrap(),
        &meta,
        Some(&mut src),
        &id,
        Default::default(),
        &mut st,
    )
    .unwrap();
    assert_eq!(n1, n2);
    assert_eq!(std::fs::read(&p1).unwrap(), std::fs::read(&p2).unwrap());

    let mut lim = session_read_limits(&a.layout, 256, 8).unwrap();
    let (back, size) = session_file_read(p1.to_str().unwrap(), &id, &mut lim, &mut st).unwrap();
    assert_eq!(size, n1);
    assert_eq!(back, img);
    // restore into another session and capture again: identical
    let b = Fake::new(99);
    let db = b.dev();
    let (o, e) = snapshot_restore(&back, &b.layout, &db, Some(&b.layout.draft));
    assert_eq!(o, RestoreOutcome::Restored, "{e}");
    let img2 = snapshot_save(
        &view,
        &b.layout,
        &db,
        Some(&b.layout.draft),
        KvReuse::default(),
        &mut reused,
    )
    .unwrap();
    // (the indexer's spare row is rewritten from `dead` by the restore, as in C++: K/V and running state compared)
    assert_eq!(img2.live, img.live);
    for (x, y) in img2.kv.iter().zip(img.kv.iter()) {
        assert_eq!(
            (&x.k, &x.v, &x.k_scale, &x.v_scale),
            (&y.k, &y.v, &y.k_scale, &y.v_scale)
        );
    }
    // identity mismatch and corruption are refused
    let mut lim = session_read_limits(&a.layout, 256, 8).unwrap();
    let wrong = SessionFileIdentity {
        model: 11,
        config: 23,
    };
    assert!(session_file_read(p1.to_str().unwrap(), &wrong, &mut lim, &mut st).is_err());
    let mut bytes = std::fs::read(&p1).unwrap();
    let k = bytes.len() / 2;
    bytes[k] ^= 1;
    std::fs::write(&p1, &bytes).unwrap();
    let mut lim = session_read_limits(&a.layout, 256, 8).unwrap();
    let r = session_file_read(p1.to_str().unwrap(), &id, &mut lim, &mut st);
    assert!(r.is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cache_put_best_take_and_superseded() {
    let a = Fake::new(5);
    let da = a.dev();
    let mk = |n: i32, ck: usize| {
        let live: Vec<i32> = (0..n).collect();
        let mut c = Checkpoint {
            ids: live[..ck].to_vec(),
            ..Default::default()
        };
        checkpoint_save(&mut c, &da, &a.layout).unwrap();
        let checks = vec![c];
        let view = ConvView {
            ids: &live,
            images: &[],
            checkpoints: &checks,
            cvec: true,
        };
        let mut r = 0;
        snapshot_save(&view, &a.layout, &da, None, KvReuse::default(), &mut r).unwrap()
    };
    let mut cache = talus_state::ConversationCache::new(talus_state::ConvCacheConfig {
        max_bytes: 1 << 30,
        max_slots: 2,
        min_tokens: 0,
        min_free_bytes: 0,
    });
    let to_entry = |img: SavedConversation| {
        let payload_bytes = img.bytes();
        talus_state::ParkedEntry {
            tokens: img.live.ids.clone(),
            img_keys: Vec::new(),
            payload: img,
            payload_bytes,
            pinned: false,
            last_used: 0,
        }
    };
    assert!(matches!(
        cache.insert_with_admission(to_entry(mk(40, 20)), None, true),
        talus_state::AdmitOutcome::Inserted { .. }
    ));
    let prompt: Vec<i32> = (0..60).collect();
    let m = cache.find_best_prefix(&prompt, None, |_| true).unwrap();
    assert_eq!(m.matched_tokens, 40);
    // Insert a newer turn of the same conversation, verify lookup picks longest prefix.
    assert!(matches!(
        cache.insert_with_admission(to_entry(mk(50, 20)), None, true),
        talus_state::AdmitOutcome::Inserted { .. }
    ));
    let m2 = cache.find_best_prefix(&prompt, None, |_| true).unwrap();
    assert_eq!(m2.matched_tokens, 50);
    let got = cache.take(m2.index).unwrap();
    assert_eq!(got.payload.live.ids.len(), 50);
    // Evicting the remaining entry clears host RAM to 0.
    assert!(cache.evict_oldest());
    assert_eq!(cache.bytes(), 0);
}

#[test]
fn save_reclaim_keeps_selected_and_pins() {
    let mk = |n: usize, pinned: bool| Checkpoint {
        ids: vec![1; n],
        gdn: vec![0; 1000],
        pinned,
        ..Default::default()
    };
    let mut chain = vec![mk(10, false), mk(20, true), mk(30, false), mk(40, false)];
    let mut cache = talus_state::ConversationCache::new(talus_state::ConvCacheConfig {
        max_bytes: 0,
        max_slots: 0,
        min_tokens: 0,
        min_free_bytes: 0,
    });
    let live = SessionSaveLive {
        state_bytes: 1 << 20,
        tokens: 40,
        images: 0,
        kv_layers: 3,
    };
    let mut calls = 0;
    let freed = session_save_reclaim(&mut chain, &mut cache, &live, 0, || {
        calls += 1;
        Some(if calls < 4 { 1 } else { u64::MAX / 2 })
    });
    // the pinned (selected) one stays; checkpoints are dropped from the back until RAM admits
    assert!(chain.iter().any(|c| c.pinned));
    assert!(freed.checkpoints >= 1);
}

#[test]
fn k8v4_snapshot_and_ring_round_trip() {
    let mut a = Fake::new(7);
    let mut b = Fake::new(99);
    // Switch QSA layers in both Fake layouts to hybrid K8V4 (`kv_hybrid = 1`, `kv_format = 3`):
    // K is INT8 (`64 B` + `2 B` scale per cell), V is Q4_0 (`36 B` per cell at `head_dim = 64`).
    for (idx, fake) in [&mut a, &mut b].into_iter().enumerate() {
        for q in &mut fake.layout.qsa[..2] {
            q.kv_int8 = 0;
            q.kv_q4 = 0;
            q.kv_hybrid = 1;
            q.kv_format = 3;
            q.pools[3] = std::ptr::null_mut();
        }
        // Also exercise a `kv_mode == 2` ring with `kv_hybrid = 1` on the draft slot (`idx == 0` & `1`).
        fake.layout.draft.kv_int8 = 0;
        fake.layout.draft.kv_q4 = 0;
        fake.layout.draft.kv_hybrid = 1;
        fake.layout.draft.kv_format = 3;
        fake.layout.draft.kv_mode = 2;
        fake.layout.draft.host_present = 1;
        fake.layout.draft.ring_ok = 1;
        fake.layout.draft.pools[3] = std::ptr::null_mut();
        let _ = idx;
    }
    let da = a.dev();
    let db = b.dev();
    let live: Vec<i32> = (0..40).collect();
    let view = ConvView {
        ids: &live,
        images: &[],
        checkpoints: &[],
        cvec: false,
    };
    let mut reused = 0usize;
    let img = snapshot_save(
        &view,
        &a.layout,
        &da,
        Some(&a.layout.draft),
        KvReuse::default(),
        &mut reused,
    )
    .expect("k8v4 snapshot_save");
    assert_eq!(img.kv.len(), 3);
    assert_eq!(img.kv[0].format, 3);
    assert_eq!(img.kv[2].format, 3);
    // 48 cells (3 pages of 16) * (64 K + 36 V + 2 K-scale) = 48 * 102 B vs INT8's 48 * 132 B.
    assert_eq!(img.kv[0].k.size(), 48 * 64);
    assert_eq!(img.kv[0].v.size(), 48 * 36);
    assert_eq!(img.kv[0].k_scale.size(), 48 * 2);
    assert_eq!(img.kv[0].v_scale.size(), 0);
    snapshot_validate(&img, &b.layout, Some(&b.layout.draft)).expect("k8v4 snapshot_validate");
    let (ok, err) = snapshot_restore(&img, &b.layout, &db, Some(&b.layout.draft));
    assert_eq!(ok, RestoreOutcome::Restored);
    assert!(err.is_empty(), "unexpected k8v4 restore error: {err:?}");
    let img2 = snapshot_save(
        &view,
        &b.layout,
        &db,
        Some(&b.layout.draft),
        KvReuse::default(),
        &mut reused,
    )
    .expect("k8v4 round-trip snapshot_save");
    for (x, y) in img2.kv.iter().zip(img.kv.iter()) {
        assert_eq!(
            (&x.k, &x.v, &x.k_scale, &x.v_scale),
            (&y.k, &y.v, &y.k_scale, &y.v_scale)
        );
    }
}

#[test]
fn each_piece_follows_paged_chunk_table() {
    // 2 pages per chunk (`chunk_shift = 1`), 4 logical pages -> logical chunks [0, 1] mapped to
    // physical chunks [0, 3], skipping unmapped physical chunks [1, 2].
    let chunk_tbl = [0i32, 3i32];
    let mut pieces = Vec::new();
    let ok = each_piece(
        chunk_tbl.as_ptr(),
        1,
        0,
        400, // 4 pages * 100 bytes/page
        16,  // 4 pages * 4 cells/page
        4,
        0,
        400,
        |off, done, len| {
            pieces.push((off, done, len));
            true
        },
    );
    assert!(ok);
    assert_eq!(pieces, vec![(0, 0, 200), (600, 200, 200)]);
}
