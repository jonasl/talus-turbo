//! D3b-2: in-process image encoders for `--vision` (the interface frozen for the native encoder).
//!
//! A GENI request may carry its pictures as pixels instead of an SVE1 file:
//! `GENI <max_new> [keys] img_keys=<hex>,... img_px=<w>x<h>,... @px <ids>`, followed at once by a binary frame (the images'
//! RGB u8, row-major, back to back, exactly sum(w*h*3) bytes, no header). The engine hands the pixels to an [`ImageEncoder`],
//! which writes the embedding rows into device memory it owns; the prompt path copies them into `emb` per chunk (D3b-1's device
//! runs). talus-model does not depend on any encoder crate: talus-vision implements the trait, talus-cli wires it.

use core::ffi::c_void;

/// talus_hip::rt raw stream / event (backend-neutral `void*`).
pub type RawStream = *mut c_void;
pub type RawEvent = *mut c_void;

/// One picture of a request: its resized RGB u8 pixels and the server's key for it (`img_keys`, #2228).
#[derive(Clone, Copy, Debug)]
pub struct PixelImage<'a> {
    pub w: u32,
    pub h: u32,
    pub rgb: &'a [u8],
    pub key: u64,
}

/// One raw picture of an `@raw` request: the encoded bytes (JPEG, PNG, BMP, GIF - the tower's
/// own decoder reads them) and the server's key.  `predict` is the server's prediction of the
/// smart_resize'd size, sent as `img_px` and checked by the encoder against what the tower
/// actually prepared: a Python predictor drifting from the tower's rules is an error, not a
/// silently wrong picture.
#[derive(Clone, Copy, Debug)]
pub struct RawImage<'a> {
    pub data: &'a [u8],
    pub key: u64,
    pub predict: Option<(u32, u32)>,
}

/// One encoded picture: `n` = `nx * ny` rows of `n_embd` f32 in device memory, in merge order, valid until
/// [`ImageEncoder::release`].
#[derive(Clone, Copy, Debug)]
pub struct EncodedImage {
    pub rows: *const f32,
    pub n: i64,
    pub nx: i64,
    pub ny: i64,
}

/// Coherent mapped host/device buffer for vision-tower embedding rows (`hipHostMallocMapped`).
/// Zero-copy on unified memory (Strix Halo): ViT writes directly to `dev_ptr` on its own stream,
/// `VisionRowCache` retains `Arc<MappedRows>`, and `UploadedPictures` exposes `dev_ptr` directly
/// to the prefill embed kernel without `hipMalloc`, `hipMemcpy`, or `hipDeviceSynchronize` on drop.
pub struct MappedRows(MappedBacking);

enum MappedBacking {
    Pinned {
        host: *mut f32,
        dev: *const f32,
        len: usize,
    },
    Vec(Vec<f32>),
}

// SAFETY: `MappedRows` is immutable once populated and its HIP mapped allocation is freed once
// all `Arc<MappedRows>` handles (cache + active prefill slots) are dropped.
unsafe impl Send for MappedRows {}
unsafe impl Sync for MappedRows {}

impl MappedRows {
    /// Allocates `len` f32s as coherent mapped host+device memory, or `None` if HIP mapped
    /// allocation is unavailable (e.g. unit tests without an active GPU runtime).
    pub fn alloc_mapped(len: usize) -> Option<Self> {
        if len == 0 {
            return Some(Self(MappedBacking::Vec(Vec::new())));
        }
        let bytes = len.checked_mul(std::mem::size_of::<f32>())?;
        let mut h: *mut c_void = std::ptr::null_mut();
        let mut d: *mut c_void = std::ptr::null_mut();
        let flags = hip_sys::hipHostMallocMapped | hip_sys::hipHostMallocCoherent;
        // SAFETY: plain HIP runtime calls; on failure `h` is freed before returning `None`.
        unsafe {
            if hip_sys::hipHostMalloc(&mut h, bytes, flags) != hip_sys::hipSuccess {
                return None;
            }
            if hip_sys::hipHostGetDevicePointer(&mut d, h, 0) != hip_sys::hipSuccess {
                let _ = hip_sys::hipHostFree(h);
                return None;
            }
        }
        Some(Self(MappedBacking::Pinned {
            host: h.cast::<f32>(),
            dev: d.cast::<f32>(),
            len,
        }))
    }

    pub fn from_vec(v: Vec<f32>) -> Self {
        if let Some(mut m) = Self::alloc_mapped(v.len()) {
            m.as_mut_slice().copy_from_slice(&v);
            return m;
        }
        Self(MappedBacking::Vec(v))
    }

    pub fn from_slice(s: &[f32]) -> Self {
        if let Some(mut m) = Self::alloc_mapped(s.len()) {
            m.as_mut_slice().copy_from_slice(s);
            return m;
        }
        Self(MappedBacking::Vec(s.to_vec()))
    }

    pub fn dev_ptr(&self) -> Option<*const f32> {
        match &self.0 {
            MappedBacking::Pinned { dev, .. } => Some(*dev),
            MappedBacking::Vec(_) => None,
        }
    }

    pub fn dev_mut_ptr(&mut self) -> Option<*mut f32> {
        match &mut self.0 {
            MappedBacking::Pinned { dev, .. } => Some((*dev).cast_mut()),
            MappedBacking::Vec(_) => None,
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        match &self.0 {
            MappedBacking::Pinned { host, len, .. } => unsafe {
                std::slice::from_raw_parts(*host, *len)
            },
            MappedBacking::Vec(v) => v.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        match &mut self.0 {
            MappedBacking::Pinned { host, len, .. } => unsafe {
                std::slice::from_raw_parts_mut(*host, *len)
            },
            MappedBacking::Vec(v) => v.as_mut_slice(),
        }
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            MappedBacking::Pinned { len, .. } => *len,
            MappedBacking::Vec(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len() * std::mem::size_of::<f32>()
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.as_slice().to_vec()
    }
}

impl Drop for MappedRows {
    fn drop(&mut self) {
        if let MappedBacking::Pinned { host, .. } = &mut self.0 {
            if !host.is_null() {
                // SAFETY: `host` was allocated by `hipHostMalloc` and no GPU stream holds a
                // reference once all `Arc<MappedRows>` owners are dropped.
                unsafe {
                    let _ = hip_sys::hipHostFree((*host).cast());
                }
                *host = std::ptr::null_mut();
            }
        }
    }
}

/// Source rows for [`upload_mapped_pictures`]: zero-copy mapped buffer or fallback host slice.
pub enum PictureSource<'a> {
    Mapped(&'a std::sync::Arc<MappedRows>),
    Slice(&'a [f32]),
}

/// Owned device-resident picture rows for one solo request or one prefilling `BSlot`.
/// Holds `Arc<MappedRows>` for zero-copy mapped pictures and frees fallback HIP buffers on `Drop`.
pub struct UploadedPictures {
    dev: Vec<*mut c_void>,
    mapped: Vec<std::sync::Arc<MappedRows>>,
    pub images: Vec<(i64, i64, *const f32)>,
    pub n_embd: i64,
}

// SAFETY: only accessed from the single serve loop thread (and dropped there).
unsafe impl Send for UploadedPictures {}

impl UploadedPictures {
    pub fn device_pictures(&self) -> crate::qwen4exp::picture::DevicePictures {
        crate::qwen4exp::picture::DevicePictures {
            images: self.images.clone(),
            n_embd: self.n_embd,
        }
    }
}

impl Drop for UploadedPictures {
    fn drop(&mut self) {
        if self.dev.is_empty() {
            return;
        }
        // SAFETY: plain HIP runtime calls; only runs when non-mapped `hipMalloc` fallback buffers
        // were allocated (mapped `Arc<MappedRows>` path skips `hipDeviceSynchronize` entirely).
        unsafe {
            hip_sys::hipDeviceSynchronize();
            for d in self.dev.drain(..) {
                hip_sys::hipFree(d);
            }
        }
    }
}

/// Expose `Arc<MappedRows>` directly as device pointers where HIP mapped allocation succeeded,
/// falling back to `hipMalloc` + `hipMemcpy` only for non-mapped host slices (SVE1 files).
pub fn upload_mapped_pictures(
    pics: &[(i64, i64, PictureSource<'_>)],
    n_embd: i64,
) -> Result<UploadedPictures, String> {
    let mut uploaded = UploadedPictures {
        dev: Vec::new(),
        mapped: Vec::with_capacity(pics.len()),
        images: Vec::with_capacity(pics.len()),
        n_embd,
    };
    for &(start, n, ref src) in pics {
        let rows: &[f32] = match src {
            PictureSource::Mapped(mr) => {
                if let Some(dev_ptr) = mr.dev_ptr() {
                    uploaded.mapped.push(std::sync::Arc::clone(mr));
                    uploaded.images.push((start, n, dev_ptr));
                    continue;
                }
                mr.as_slice()
            }
            PictureSource::Slice(s) => s,
        };
        let bytes = std::mem::size_of_val(rows);
        let mut d: *mut c_void = std::ptr::null_mut();
        // SAFETY: plain HIP runtime calls. Use a non-blocking stream so fallback uploads never
        // invalidate a concurrent OverlapWorker ThreadLocal graph capture.
        unsafe {
            if hip_sys::hipMalloc(&mut d, bytes) != hip_sys::hipSuccess {
                return Err("native vision: device allocation failed".into());
            }
            uploaded.dev.push(d);
            let mut stream: hip_sys::hipStream_t = std::ptr::null_mut();
            let copy_ok =
                if hip_sys::hipStreamCreateWithFlags(&mut stream, hip_sys::hipStreamNonBlocking)
                    == hip_sys::hipSuccess
                    && !stream.is_null()
                {
                    let rc = hip_sys::hipMemcpyAsync(
                        d,
                        rows.as_ptr().cast(),
                        bytes,
                        hip_sys::hipMemcpyHostToDevice,
                        stream,
                    );
                    let sync_rc = if rc == hip_sys::hipSuccess {
                        hip_sys::hipStreamSynchronize(stream)
                    } else {
                        rc
                    };
                    let _ = hip_sys::hipStreamDestroy(stream);
                    rc == hip_sys::hipSuccess && sync_rc == hip_sys::hipSuccess
                } else {
                    hip_sys::hipMemcpy(
                        d,
                        rows.as_ptr().cast(),
                        bytes,
                        hip_sys::hipMemcpyHostToDevice,
                    ) == hip_sys::hipSuccess
                };
            if !copy_ok {
                return Err("native vision: upload failed".into());
            }
        }
        uploaded.images.push((start, n, d as *const f32));
    }
    Ok(uploaded)
}

/// Synchronously upload host picture slices `(start, n, rows)` to device memory owned by `UploadedPictures`.
pub fn upload_device_pictures(
    pics: &[(i64, i64, &[f32])],
    n_embd: i64,
) -> Result<UploadedPictures, String> {
    let wrapped: Vec<(i64, i64, PictureSource<'_>)> = pics
        .iter()
        .map(|&(start, n, rows)| (start, n, PictureSource::Slice(rows)))
        .collect();
    upload_mapped_pictures(&wrapped, n_embd)
}

/// Host LRU cache of vision-tower embedding rows, keyed by the server's `img_keys` hash.
/// Mirrors `VisionRowCache` in `src/program/generate.cpp` for pure-Rust `cb_run_serve_loop`.
pub struct VisionRowCache {
    held: std::collections::HashMap<u64, VisionRowEntry>,
    cap: usize,
    bytes: usize,
    seq: u64,
    /// Rows served without a tower pass, since the engine loaded.
    hits: u64,
    /// The tower's resident device bytes, and the pressure-floor claim it
    /// causes, both fixed once the tower is loaded.  `VROW` reporting turns on
    /// when either claim is real: a loaded tower, or a row cache with capacity,
    /// since the cache's footprint is measured independently of the tower and
    /// the subprocess encoder's mode has a live cache with no engine-side
    /// tower at all.
    tower_bytes: u64,
    floor_bytes: u64,
    wire: bool,
}

struct VisionRowEntry {
    n: i64,
    nx: i64,
    ny: i64,
    seq: u64,
    rows: std::sync::Arc<MappedRows>,
}

impl VisionRowCache {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            held: std::collections::HashMap::new(),
            cap: cap_bytes,
            bytes: 0,
            seq: 0,
            hits: 0,
            tower_bytes: 0,
            floor_bytes: 0,
            wire: false,
        }
    }

    /// Record what the vision tower holds resident and the pressure-floor
    /// claim it caused, both engine-side measurements.  Reporting turns on if
    /// either claim is real - a loaded tower, or this cache having capacity at
    /// all - so the server never shows a cache with an unknown residency, and
    /// never hides one whose footprint is being measured.
    pub fn set_residency(&mut self, tower_bytes: u64, floor_bytes: u64) {
        self.tower_bytes = tower_bytes;
        self.floor_bytes = floor_bytes;
        self.wire = tower_bytes > 0 || self.cap > 0;
        self.emit();
    }

    /// `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>`,
    /// bytes throughout. Emitted on load and on every event that moves the
    /// cache's footprint or its hit count, so the server's copy never needs a
    /// clock of its own to stay current.
    fn emit(&self) {
        if self.wire {
            println!(
                "VROW {} {} {} {} {} {}",
                self.bytes,
                self.cap,
                self.held.len(),
                self.hits,
                self.tower_bytes,
                self.floor_bytes
            );
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The engine's own view of what the cache is holding - bytes, entries,
    /// and rows served without a tower pass - the same figures the serve loop
    /// ships on `VROW`. Read by tests; the serve loop reads nothing, it
    /// reports.
    #[allow(dead_code)] // the wire line is this number's production delivery
    pub fn stats(&self) -> (usize, usize, u64) {
        (self.bytes, self.held.len(), self.hits)
    }

    /// Whether this cache reports on `VROW` - true once a tower is loaded or
    /// the cache has capacity.  Read by tests; the emit gate itself is private
    /// and speaks only through stdout.
    #[allow(dead_code)] // the wire line is this flag's production delivery
    pub fn wired(&self) -> bool {
        self.wire
    }

    pub fn get(&mut self, key: u64) -> Option<(i64, i64, i64, std::sync::Arc<MappedRows>)> {
        if self.cap == 0 {
            return None;
        }
        let e = self.held.get_mut(&key)?;
        self.seq = self.seq.wrapping_add(1);
        e.seq = self.seq;
        let hit = (e.n, e.nx, e.ny, std::sync::Arc::clone(&e.rows));
        // The report moves only the hit counter, and `e`'s borrow has ended by
        // now; emitting after materialising the tuple keeps the two apart.
        self.hits = self.hits.wrapping_add(1);
        self.emit();
        Some(hit)
    }

    pub fn peek(&self, key: u64) -> Option<(i64, i64, i64, std::sync::Arc<MappedRows>)> {
        if self.cap == 0 {
            return None;
        }
        let e = self.held.get(&key)?;
        Some((e.n, e.nx, e.ny, std::sync::Arc::clone(&e.rows)))
    }

    pub fn put_mapped(
        &mut self,
        key: u64,
        n: i64,
        nx: i64,
        ny: i64,
        rows: std::sync::Arc<MappedRows>,
    ) {
        if self.cap == 0 || rows.is_empty() {
            return;
        }
        if let Some(old) = self.held.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.rows.byte_len());
        }
        let add_bytes = rows.byte_len();
        self.bytes = self.bytes.saturating_add(add_bytes);
        self.seq = self.seq.wrapping_add(1);
        self.held.insert(
            key,
            VisionRowEntry {
                n,
                nx,
                ny,
                seq: self.seq,
                rows,
            },
        );
        while self.bytes > self.cap && self.held.len() > 1 {
            let Some(&victim) = self.held.iter().min_by_key(|(_, e)| e.seq).map(|(k, _)| k) else {
                break;
            };
            if let Some(old) = self.held.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(old.rows.byte_len());
            }
        }
        self.emit();
    }

    pub fn put(&mut self, key: u64, n: i64, nx: i64, ny: i64, rows: &[f32]) {
        if self.cap == 0 || rows.is_empty() {
            return;
        }
        self.put_mapped(
            key,
            n,
            nx,
            ny,
            std::sync::Arc::new(MappedRows::from_slice(rows)),
        );
    }

    /// Drop all cached image rows and report the bytes released (emitting an updated `VROW` line).
    pub fn clear(&mut self) -> usize {
        let freed = self.bytes;
        if self.held.is_empty() && freed == 0 {
            return 0;
        }
        self.held.clear();
        self.bytes = 0;
        self.emit();
        freed
    }
}

pub trait ImageEncoder: Send {
    /// checked == the model's n_embd at load
    fn n_embd(&self) -> i64;
    /// rows per request; the engine refuses a request above it (ERR)
    fn max_rows(&self) -> i64;
    /// Enqueue the work on `stream`; returns rows valid until `release()`; records `done` after the last write.
    fn encode(
        &mut self,
        imgs: &[PixelImage],
        stream: RawStream,
        done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String>;
    /// The `@raw` form: encode whole pictures - the encoder decodes, resizes and normalises them
    /// itself (the tower's own `prepare_image`), so the server needed no size agreement beyond
    /// its pad-token count.  An encoder without a tower refuses: the mock only knows resized
    /// pixels.
    fn encode_raw(
        &mut self,
        _raws: &[RawImage],
        _stream: RawStream,
        _done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String> {
        Err("this encoder takes resized pixels only (@px); @raw needs the native tower".into())
    }
    /// Encode one `@px` picture to host rows `(n, nx, ny, rows)` without uploading to device.
    fn encode_one_host(&mut self, im: &PixelImage) -> Result<(i64, i64, i64, Vec<f32>), String>;
    /// Encode one `@raw` picture to host rows `(n, nx, ny, rows)` without uploading to device.
    fn encode_one_raw_host(&mut self, _im: &RawImage) -> Result<(i64, i64, i64, Vec<f32>), String> {
        Err("this encoder takes resized pixels only (@px); @raw needs the native tower".into())
    }
    /// Zero-copy encode of one `@px` picture directly into coherent mapped memory (`MappedRows`).
    fn encode_one_mapped(
        &mut self,
        im: &PixelImage,
    ) -> Result<(i64, i64, i64, std::sync::Arc<MappedRows>), String> {
        let (n, nx, ny, rows) = self.encode_one_host(im)?;
        Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))))
    }
    /// Zero-copy encode of one `@raw` picture directly into coherent mapped memory (`MappedRows`).
    fn encode_one_raw_mapped(
        &mut self,
        im: &RawImage,
    ) -> Result<(i64, i64, i64, std::sync::Arc<MappedRows>), String> {
        let (n, nx, ny, rows) = self.encode_one_raw_host(im)?;
        Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))))
    }
    /// The tower's own decode+resize time (ms) for the last `encode_one_*` on this encoder,
    /// apart from the matrix products that follow it.  A host that times the whole intake
    /// (the `VMS` line) publishes this split so a caller comparing against an encoder fed
    /// already-resized pixels sees the same scope on both sides.  `None` for encoders with
    /// no tower to ask (the mock) or a libtalus_kernels.so predating `tk_vision_last_phase_ms`.
    fn last_prep_ms(&self) -> Option<f64> {
        None
    }
    /// Upload host rows for one picture to device memory owned until `release()`.
    fn upload_rows(
        &mut self,
        rows: &[f32],
        n: i64,
        nx: i64,
        ny: i64,
        stream: RawStream,
    ) -> Result<EncodedImage, String>;
    /// Record `done` on `stream` after all `upload_rows` calls.
    fn finish_upload(&mut self, stream: RawStream, done: RawEvent) -> Result<(), String>;
    /// `VGEOM`: geometry constants a server's own smart_resize predictor must take from the
    /// engine (align, min_tokens, max_tokens) rather than guess.  Only the tower knows its own
    /// bounds; the mock has none.
    fn geom(&self) -> Option<(i64, i64, i64)> {
        None
    }
    /// called by the engine after the request's prompt pass (also after an ERR or a cancelled read)
    fn release(&mut self);
}

/// Largest frame the engine accepts (the server's cap 4096 bound: 2048 x 2048 x 3).
pub const MAX_FRAME_BYTES: usize = 12 << 20;

/// The `img_px=<w>x<h>,...` list of a GENI line, and whether the line is the pixel form (`@px` where the SVE path stands).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PixelSpec {
    pub sizes: Vec<(u32, u32)>,
    /// sum(w * h * 3), the frame's exact length
    pub bytes: usize,
}

/// `img_px` grammar: `<w>x<h>` entries joined by ',', w and h decimal 1..=65535. None = malformed.
pub fn parse_img_px(v: &str) -> Option<PixelSpec> {
    let mut sizes = Vec::new();
    let mut bytes = 0usize;
    for e in v.split(',') {
        let (w, h) = e.split_once('x')?;
        if w.is_empty()
            || h.is_empty()
            || !w.bytes().all(|b| b.is_ascii_digit())
            || !h.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let (w, h): (u32, u32) = (w.parse().ok()?, h.parse().ok()?);
        if w == 0 || h == 0 || w > 65535 || h > 65535 {
            return None;
        }
        bytes = bytes.checked_add((w as usize).checked_mul(h as usize)?.checked_mul(3)?)?;
        sizes.push((w, h));
    }
    (!sizes.is_empty()).then_some(PixelSpec { sizes, bytes })
}

/// `img_bytes` grammar (the `@raw` form): the frame's exact per-picture byte lengths, `<n>[,<n>...]`
/// decimal, non-empty and capped so a frame stays sane. None = malformed.
pub fn parse_img_bytes(v: &str) -> Option<Vec<u64>> {
    let mut lens = Vec::new();
    for e in v.split(',') {
        if e.is_empty() || !e.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let n: u64 = e.parse().ok()?;
        if n == 0 || n > MAX_FRAME_BYTES as u64 {
            return None;
        }
        lens.push(n);
    }
    (!lens.is_empty()).then_some(lens)
}

/// What the stdin reader must do after a protocol line: `Some(n)` = read exactly `n` raw bytes (the frame) before the next line.
/// Only a GENI line in the pixel form (an `@px` token with its `img_px=` key, or the `@raw` form with
/// `img_bytes=`) carries a frame; ditto `BGENI`, the batch slot admission, which the engine rewrites
/// to a GENI only after this reader has handed the frame over.  A malformed size list = no frame can
/// be framed (the engine answers ERR and the client's bytes then arrive as lines: documented, the
/// server never sends that).
pub fn frame_len(line: &str) -> Option<usize> {
    if !line.starts_with("GENI ") && !line.starts_with("BGENI ") && !line.starts_with("BPREFILL ") {
        return None;
    }
    let mut px = None;
    let mut by = None;
    let mut at_px = false;
    let mut at_raw = false;
    for tok in line.split(' ') {
        if let Some(v) = tok.strip_prefix("img_px=") {
            px = Some(v);
        } else if let Some(v) = tok.strip_prefix("img_bytes=") {
            by = Some(v);
        } else if tok == "@px" {
            at_px = true;
            break; // ids follow
        } else if tok == "@raw" {
            at_raw = true;
            break; // ids follow
        } else if !tok.contains('=')
            && tok != "GENI"
            && tok != "BGENI"
            && tok != "BPREFILL"
            && !tok.bytes().all(|b| b.is_ascii_digit())
        {
            break; // an SVE path: no frame
        }
    }
    if at_raw {
        return by
            .and_then(parse_img_bytes)
            .map(|l| l.iter().sum::<u64>() as usize);
    }
    if !at_px {
        return None;
    }
    px.and_then(parse_img_px).map(|s| s.bytes)
}

/// The stdin reader's frame step: after `line`, read its frame (if it carries one) from `r`. Ok(None) = no frame; Ok(Some(v)) =
/// the frame (empty when over [`MAX_FRAME_BYTES`]: those bytes are read and dropped); Err = the input ended inside the frame.
#[allow(clippy::result_unit_err)]
pub fn read_frame(line: &str, r: &mut impl std::io::Read) -> Result<Option<Vec<u8>>, ()> {
    let Some(len) = frame_len(line) else {
        return Ok(None);
    };
    if len <= MAX_FRAME_BYTES {
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).map_err(|_| ())?;
        Ok(Some(buf))
    } else {
        let n = std::io::copy(
            &mut std::io::Read::take(&mut *r, len as u64),
            &mut std::io::sink(),
        )
        .map_err(|_| ())?;
        if n == len as u64 {
            Ok(Some(Vec::new()))
        } else {
            Err(())
        }
    }
}

/// Test encoder (D3b-2 gate; `TALUS_VISION_MOCK=<dir>`): the rows of picture `key` are the SVE1 file `<dir>/<key as 16 hex>.sve`
/// (one record); the pixels are only checked for size. It copies the rows into device memory it owns, on the request's stream,
/// and records `done` there, so the engine path (event wait, device runs, release) is the real one. Not a shipping path.
pub struct MockEncoder {
    dir: std::path::PathBuf,
    n_embd: i64,
    max_rows: i64,
    dev: Vec<*mut c_void>,
    host: Vec<Vec<f32>>,
}

// SAFETY: the device pointers are only used from the serve loop's thread, between encode() and release().
unsafe impl Send for MockEncoder {}

impl MockEncoder {
    pub fn new(dir: impl Into<std::path::PathBuf>, n_embd: i64, max_rows: i64) -> Self {
        Self {
            dir: dir.into(),
            n_embd,
            max_rows,
            dev: Vec::new(),
            host: Vec::new(),
        }
    }

    /// One SVE1 record: (n, nx, ny, rows).
    fn read(&self, key: u64) -> Result<(i64, i64, i64, Vec<f32>), String> {
        let p = self.dir.join(format!("{key:016x}.sve"));
        let b = std::fs::read(&p).map_err(|e| format!("mock encoder: {}: {e}", p.display()))?;
        if b.len() < 20 {
            return Err(format!("mock encoder: {}: short", p.display()));
        }
        let h: Vec<i32> = (0..5)
            .map(|i| i32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect();
        let (n, nx, ny, w) = (h[1] as i64, h[2] as i64, h[3] as i64, h[4] as i64);
        if h[0] != 0x3145_5653
            || w != self.n_embd
            || n != nx * ny
            || b.len() != 20 + (n * w) as usize * 4
        {
            return Err(format!(
                "mock encoder: {}: not one SVE1 record of width {}",
                p.display(),
                self.n_embd
            ));
        }
        Ok((
            n,
            nx,
            ny,
            b[20..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ))
    }
}

impl ImageEncoder for MockEncoder {
    fn n_embd(&self) -> i64 {
        self.n_embd
    }
    fn max_rows(&self) -> i64 {
        self.max_rows
    }
    fn encode_one_host(&mut self, im: &PixelImage) -> Result<(i64, i64, i64, Vec<f32>), String> {
        if im.rgb.len() != im.w as usize * im.h as usize * 3 {
            return Err("mock encoder: pixel bytes do not match the size".into());
        }
        self.read(im.key)
    }
    fn upload_rows(
        &mut self,
        rows: &[f32],
        n: i64,
        nx: i64,
        ny: i64,
        stream: RawStream,
    ) -> Result<EncodedImage, String> {
        let bytes = std::mem::size_of_val(rows);
        let mut d: *mut c_void = std::ptr::null_mut();
        // SAFETY: plain HIP runtime calls; `rows` stays alive in self.host when async.
        unsafe {
            if hip_sys::hipMalloc(&mut d, bytes) != hip_sys::hipSuccess {
                return Err("mock encoder: device allocation failed".into());
            }
            self.dev.push(d);
            if stream.is_null() {
                if hip_sys::hipMemcpy(
                    d,
                    rows.as_ptr().cast(),
                    bytes,
                    hip_sys::hipMemcpyHostToDevice,
                ) != hip_sys::hipSuccess
                {
                    return Err("mock encoder: upload failed".into());
                }
            } else {
                if hip_sys::hipMemcpyAsync(
                    d,
                    rows.as_ptr().cast(),
                    bytes,
                    hip_sys::hipMemcpyHostToDevice,
                    stream as _,
                ) != hip_sys::hipSuccess
                {
                    return Err("mock encoder: upload failed".into());
                }
                self.host.push(rows.to_vec());
            }
        }
        Ok(EncodedImage {
            rows: d as *const f32,
            n,
            nx,
            ny,
        })
    }
    fn finish_upload(&mut self, stream: RawStream, done: RawEvent) -> Result<(), String> {
        // SAFETY: plain HIP runtime call
        if unsafe { hip_sys::hipEventRecord(done as _, stream as _) } != hip_sys::hipSuccess {
            return Err("mock encoder: event record failed".into());
        }
        Ok(())
    }
    fn encode(
        &mut self,
        imgs: &[PixelImage],
        stream: RawStream,
        done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String> {
        self.release();
        let mut out = Vec::new();
        for im in imgs {
            let (n, nx, ny, rows) = self.encode_one_host(im)?;
            out.push(self.upload_rows(&rows, n, nx, ny, stream)?);
        }
        self.finish_upload(stream, done)?;
        Ok(out)
    }
    fn release(&mut self) {
        if self.dev.is_empty() {
            return;
        }
        // SAFETY: the engine calls release() after the prompt pass; free waits for the device to finish with the buffers
        unsafe {
            hip_sys::hipDeviceSynchronize();
            for d in self.dev.drain(..) {
                hip_sys::hipFree(d);
            }
        }
        self.host.clear();
    }
}

/// The `tk_vision_*` group (src/vision/tk_vision.h); aliases so the struct fields stay readable.
type FnVisionLoad = unsafe extern "C" fn(
    *const core::ffi::c_char,
    core::ffi::c_long,
    *mut core::ffi::c_char,
    usize,
) -> *mut c_void;
type FnVisionEncode = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    core::ffi::c_long,
    core::ffi::c_long,
    *mut f32,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_char,
    usize,
) -> core::ffi::c_long;
type FnVisionEncodeRaw = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    core::ffi::c_long,
    *mut *const f32,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_char,
    usize,
) -> core::ffi::c_long;
type FnVisionEncodeDev = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    core::ffi::c_long,
    core::ffi::c_long,
    *mut f32,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_char,
    usize,
) -> core::ffi::c_long;
type FnVisionAllocDev = unsafe extern "C" fn(*mut c_void, core::ffi::c_long) -> *mut f32;
type FnVisionEncodeRawDev = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    core::ffi::c_long,
    FnVisionAllocDev,
    *mut c_void,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_long,
    *mut core::ffi::c_char,
    usize,
) -> core::ffi::c_long;
type FnVisionLastPhaseMs =
    unsafe extern "C" fn(*const c_void, *mut core::ffi::c_double, *mut core::ffi::c_double);
type FnVisionDestroy = unsafe extern "C" fn(*mut c_void);

/// Native in-engine vision tower: the Strata vision tower compiled into
/// libtalus_kernels.so behind `tk_vision_*` (src/vision/tk_vision.h), resolved with dlsym exactly
/// as the other tk_* groups are.  The tower reads its rows back to the host itself, so this side
/// owns what the trait asks for: the device buffers, the stream ordering, and the `done` event —
/// the same discipline [`MockEncoder`] shows, minus the disk.
pub struct NativeEncoder {
    tower: *mut c_void,
    n_embd: i64,
    max_rows: i64,
    align: i64,
    /// the mmproj's token bounds (tk_vision_info out8[6]/[7]): `VGEOM` answers them so a server's
    /// geometry predictor takes its constants from the engine instead of guessing them
    min_tokens: i64,
    max_tokens: i64,
    device_bytes: u64,
    dev: Vec<*mut c_void>,
    host: Vec<Vec<f32>>,
    /// `TALUS_VISION_DUMP=<dir>`: write each encode's rows as an SVE1 record (`{key:016x}.sve`,
    /// the same file the mock encoder reads) — the C1 parity harness compares those against the
    /// reference tower's records bit for bit, and the dumps run the engine path through the mock.
    dump: Option<std::path::PathBuf>,
    encode_c: FnVisionEncode,
    /// absent on a libtalus_kernels.so built without tk_vision_encode_raw: @raw then refuses
    /// tower does, and @px keeps working
    encode_raw_c: Option<FnVisionEncodeRaw>,
    encode_dev_c: Option<FnVisionEncodeDev>,
    encode_raw_dev_c: Option<FnVisionEncodeRawDev>,
    /// absent on a libtalus_kernels.so predating tk_vision_last_phase_ms: the @raw path then
    /// reports the engine-measured total alone, with no prep split
    last_phase_c: Option<FnVisionLastPhaseMs>,
    destroy: FnVisionDestroy,
}

// SAFETY: the device pointers and the tower handle are only used from the serve loop's thread,
// between encode() and release() (as for MockEncoder; the tower itself is touched nowhere else).
unsafe impl Send for NativeEncoder {}

/// The tower's error-buffer size (`TK_VISION_ERRLEN`).
const VISION_ERRLEN: usize = 256;

impl NativeEncoder {
    /// Load the mmproj and warm up the tower (a few seconds; the caller does it once at engine
    /// start).  A libtalus_kernels.so without the tower, or a refused mmproj, is an Err with the
    /// tower's own reason — the serve loop then answers pixel requests honestly rather than
    /// dying.  `max_rows` is the per-request row cap (the engine's ERR line above it).
    pub fn open(mmproj: &std::path::Path, max_rows: i64) -> Result<Self, String> {
        let path = match std::ffi::CString::new(mmproj.to_string_lossy().as_bytes()) {
            Ok(p) => p,
            Err(_) => return Err("native vision: mmproj path contains a NUL".into()),
        };
        let mut err = [0 as core::ffi::c_char; VISION_ERRLEN];
        let mut info = [0 as core::ffi::c_long; 8];
        // SAFETY: dlsym on the process's global symbols (the library was dlopen'ed RTLD_GLOBAL),
        // then the tower's load/info calls; only the encode/destroy pointers outlive this block.
        unsafe {
            use crate::qwen4exp::ffi::load_sym_from as l;
            let n = std::ptr::null_mut();
            let load: FnVisionLoad = l(n, "tk_vision_load")?;
            let info_f: unsafe extern "C" fn(
                *const c_void,
                *mut core::ffi::c_long,
            ) -> core::ffi::c_long = l(n, "tk_vision_info")?;
            let encode_c: FnVisionEncode = l(n, "tk_vision_encode")?;
            // optional by design: an older libtalus_kernels.so has no @raw, and the tower must
            // still load (@px works) rather than die on a missing symbol
            let encode_raw_c: Option<FnVisionEncodeRaw> = l(n, "tk_vision_encode_raw").ok();
            let encode_dev_c: Option<FnVisionEncodeDev> = l(n, "tk_vision_encode_dev").ok();
            let encode_raw_dev_c: Option<FnVisionEncodeRawDev> =
                l(n, "tk_vision_encode_raw_dev").ok();
            let last_phase_c: Option<FnVisionLastPhaseMs> = l(n, "tk_vision_last_phase_ms").ok();
            let destroy: FnVisionDestroy = l(n, "tk_vision_destroy")?;
            let tower = load(path.as_ptr(), 0, err.as_mut_ptr(), VISION_ERRLEN);
            if tower.is_null() {
                return Err(format!("native vision: {}", cstr(&err)));
            }
            let device_bytes = info_f(tower, info.as_mut_ptr()).max(0) as u64;
            Ok(Self {
                tower,
                n_embd: info[0],
                max_rows,
                align: info[5],
                min_tokens: info[6],
                max_tokens: info[7],
                device_bytes,
                dev: Vec::new(),
                host: Vec::new(),
                dump: std::env::var_os("TALUS_VISION_DUMP").map(std::path::PathBuf::from),
                encode_c,
                encode_raw_c,
                encode_dev_c,
                encode_raw_dev_c,
                last_phase_c,
                destroy,
            })
        }
    }

    /// Device bytes held at load (weights + arena).  On Strix Halo's unified memory these are
    /// host pages the pressure guard must count before the first request: the engine raises its
    /// `MemAvailable` floor by [`Self::floor_claim`].
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// What the tower takes off the host's available memory, plus the tower's host-side working
    /// set during an encode (prepared CHW, the returned rows, and one frame at most): rounded to
    /// MiB to keep a noisy number out of the floor.
    pub fn floor_claim(&self) -> u64 {
        self.device_bytes.div_ceil(256 * 1024 * 1024) * 256 * 1024 * 1024 + 512 * 1024 * 1024
    }
}

impl Drop for NativeEncoder {
    fn drop(&mut self) {
        // SAFETY: the serve loop drops the encoder after its last request completed and released.
        unsafe { (self.destroy)(self.tower) }
    }
}

/// Render the tower's C error buffer (an errlen-sized char array) as a String.
/// # Safety
/// `b` must be a NUL-terminated C string within its array.
fn cstr(b: &[core::ffi::c_char]) -> String {
    // SAFETY: the tower fills it with snprintf, so it is a valid C string.
    unsafe {
        std::ffi::CStr::from_ptr(b.as_ptr())
            .to_string_lossy()
            .into_owned()
    }
}

/// `TALUS_VISION_DUMP`: one SVE1 record (the mock encoder's file format, named by the key).
/// Best-effort: a failed dump warns and never fails the request.
fn dump_sve(dir: &std::path::Path, key: u64, n: i64, nx: i64, ny: i64, n_embd: i64, rows: &[f32]) {
    let p = dir.join(format!("{key:016x}.sve"));
    let res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&p)?;
        let hdr = [
            (0x3145_5653i32, 4),
            (n as i32, 4),
            (nx as i32, 4),
            (ny as i32, 4),
            (n_embd as i32, 4),
        ];
        for (v, _) in hdr {
            f.write_all(&v.to_le_bytes())?;
        }
        for r in rows {
            f.write_all(&r.to_le_bytes())?;
        }
        f.flush()
    })();
    if let Err(e) = res {
        eprintln!("native vision: dump {p:?} failed: {e}");
    }
}

impl ImageEncoder for NativeEncoder {
    fn n_embd(&self) -> i64 {
        self.n_embd
    }
    fn max_rows(&self) -> i64 {
        self.max_rows
    }
    fn encode_one_host(&mut self, im: &PixelImage) -> Result<(i64, i64, i64, Vec<f32>), String> {
        if im.rgb.len() != im.w as usize * im.h as usize * 3 {
            return Err("native vision: pixel bytes do not match the size".into());
        }
        let (w, h) = (im.w as i64, im.h as i64);
        if w % self.align != 0 || h % self.align != 0 {
            return Err(format!(
                "native vision: picture {w}x{h} is not a multiple of the {} grid (server and \
                 tower must agree on smart_resize)",
                self.align
            ));
        }
        let want = (w / self.align) * (h / self.align);
        let mut rows = vec![0f32; want as usize * self.n_embd as usize];
        let mut nx = 0;
        let mut ny = 0;
        let mut err = [0 as core::ffi::c_char; VISION_ERRLEN];
        // SAFETY: plain C-ABI call; `rows` is sized for the grid the tower will report for an
        // aligned picture.
        let n = unsafe {
            (self.encode_c)(
                self.tower,
                im.rgb.as_ptr(),
                w,
                h,
                rows.as_mut_ptr(),
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                VISION_ERRLEN,
            )
        };
        if n < 0 {
            return Err(cstr(&err));
        }
        if n != want || nx * ny != n {
            return Err(format!(
                "native vision: tower gave {n} rows ({nx}x{ny}), the resized grid wanted {want}"
            ));
        }
        if let Some(dir) = &self.dump {
            dump_sve(dir, im.key, n, nx, ny, self.n_embd, &rows);
        }
        Ok((n, nx, ny, rows))
    }
    fn encode_one_mapped(
        &mut self,
        im: &PixelImage,
    ) -> Result<(i64, i64, i64, std::sync::Arc<MappedRows>), String> {
        let Some(encode_dev_c) = self.encode_dev_c else {
            let (n, nx, ny, rows) = self.encode_one_host(im)?;
            return Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))));
        };
        if im.rgb.len() != im.w as usize * im.h as usize * 3 {
            return Err("native vision: pixel bytes do not match the size".into());
        }
        let (w, h) = (im.w as i64, im.h as i64);
        if w % self.align != 0 || h % self.align != 0 {
            return Err(format!(
                "native vision: picture {w}x{h} is not a multiple of the {} grid (server and \
                 tower must agree on smart_resize)",
                self.align
            ));
        }
        let want = (w / self.align) * (h / self.align);
        let Some(mut mr) = MappedRows::alloc_mapped(want as usize * self.n_embd as usize) else {
            let (n, nx, ny, rows) = self.encode_one_host(im)?;
            return Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))));
        };
        let Some(dst_dev) = mr.dev_mut_ptr() else {
            let (n, nx, ny, rows) = self.encode_one_host(im)?;
            return Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))));
        };
        let mut nx = 0;
        let mut ny = 0;
        let mut err = [0 as core::ffi::c_char; VISION_ERRLEN];
        let n = unsafe {
            encode_dev_c(
                self.tower,
                im.rgb.as_ptr(),
                w,
                h,
                dst_dev,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                VISION_ERRLEN,
            )
        };
        if n < 0 {
            return Err(cstr(&err));
        }
        if n != want || nx * ny != n {
            return Err(format!(
                "native vision: tower gave {n} rows ({nx}x{ny}), the resized grid wanted {want}"
            ));
        }
        if let Some(dir) = &self.dump {
            dump_sve(dir, im.key, n, nx, ny, self.n_embd, mr.as_slice());
        }
        Ok((n, nx, ny, std::sync::Arc::new(mr)))
    }
    fn encode_one_raw_mapped(
        &mut self,
        im: &RawImage,
    ) -> Result<(i64, i64, i64, std::sync::Arc<MappedRows>), String> {
        let Some(encode_raw_dev_c) = self.encode_raw_dev_c else {
            let (n, nx, ny, rows) = self.encode_one_raw_host(im)?;
            return Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))));
        };
        unsafe extern "C" fn alloc_cb(ctx: *mut c_void, nfloats: core::ffi::c_long) -> *mut f32 {
            let slot = &mut *ctx.cast::<Option<MappedRows>>();
            let Ok(len) = usize::try_from(nfloats) else {
                return std::ptr::null_mut();
            };
            let Some(mut mr) = MappedRows::alloc_mapped(len) else {
                return std::ptr::null_mut();
            };
            let Some(dev) = mr.dev_mut_ptr() else {
                return std::ptr::null_mut();
            };
            *slot = Some(mr);
            dev
        }
        let mut slot: Option<MappedRows> = None;
        let mut err = [0 as core::ffi::c_char; VISION_ERRLEN];
        let mut nfloats = 0;
        let mut nx = 0;
        let mut ny = 0;
        let n = unsafe {
            encode_raw_dev_c(
                self.tower,
                im.data.as_ptr(),
                im.data.len() as core::ffi::c_long,
                alloc_cb,
                (&mut slot as *mut Option<MappedRows>).cast::<c_void>(),
                &mut nfloats,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                VISION_ERRLEN,
            )
        };
        if n < 0 {
            if slot.is_none() && cstr(&err).contains("mapped output allocation failed") {
                let (n, nx, ny, rows) = self.encode_one_raw_host(im)?;
                return Ok((n, nx, ny, std::sync::Arc::new(MappedRows::from_vec(rows))));
            }
            return Err(cstr(&err));
        }
        let mr = slot.ok_or_else(|| "native vision: missing mapped output".to_string())?;
        if nfloats as usize != n as usize * self.n_embd as usize || nx * ny != n {
            return Err(format!(
                "native vision: @raw gave {n} rows ({nx}x{ny}) but {nfloats} floats"
            ));
        }
        if let Some((pw, ph)) = im.predict {
            if nx * self.align != pw as i64 || ny * self.align != ph as i64 {
                return Err(format!(
                    "native vision: geometry drift - server predicted a {pw}x{ph} picture \
                     ({} cells), tower prepared {}x{} ({nx}x{ny} cells); server and tower \
                     must agree on smart_resize",
                    pw as i64 / self.align * (ph as i64 / self.align),
                    nx * self.align,
                    ny * self.align,
                ));
            }
        }
        if let Some(dir) = &self.dump {
            dump_sve(dir, im.key, n, nx, ny, self.n_embd, mr.as_slice());
        }
        Ok((n, nx, ny, std::sync::Arc::new(mr)))
    }
    /// The tower's phase split of its last encode: the preparation part, so the serve loop can
    /// report what an encoder fed already-resized pixels would not have paid.  `None` when the
    /// library predates the symbol or the tower never ran.
    fn last_prep_ms(&self) -> Option<f64> {
        let last_phase_c = self.last_phase_c?;
        let mut prep = -1.0;
        let mut tower = -1.0;
        // SAFETY: dlsym'd tk_vision_last_phase_ms; it only reads the handle's two doubles.
        unsafe { last_phase_c(self.tower as *const c_void, &mut prep, &mut tower) };
        (prep >= 0.0).then_some(prep)
    }
    fn encode_one_raw_host(&mut self, im: &RawImage) -> Result<(i64, i64, i64, Vec<f32>), String> {
        let encode_raw_c = match self.encode_raw_c {
            Some(f) => f,
            None => {
                return Err(
                    "native vision: libtalus_kernels.so has no tk_vision_encode_raw (@raw \
                     unsupported)"
                        .into(),
                )
            }
        };
        let mut err = [0 as core::ffi::c_char; VISION_ERRLEN];
        let mut rows_out: *const f32 = std::ptr::null();
        let mut nfloats = 0;
        let mut nx = 0;
        let mut ny = 0;
        // SAFETY: plain C-ABI call; *rows_out points into the tower's scratch (copied out before returning).
        let n = unsafe {
            encode_raw_c(
                self.tower,
                im.data.as_ptr(),
                im.data.len() as core::ffi::c_long,
                &mut rows_out,
                &mut nfloats,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                VISION_ERRLEN,
            )
        };
        if n < 0 {
            return Err(cstr(&err));
        }
        if nfloats as usize != n as usize * self.n_embd as usize || nx * ny != n {
            return Err(format!(
                "native vision: @raw gave {n} rows ({nx}x{ny}) but {nfloats} floats"
            ));
        }
        if let Some((pw, ph)) = im.predict {
            if nx * self.align != pw as i64 || ny * self.align != ph as i64 {
                return Err(format!(
                    "native vision: geometry drift - server predicted a {pw}x{ph} picture \
                     ({} cells), tower prepared {}x{} ({nx}x{ny} cells); server and tower \
                     must agree on smart_resize",
                    pw as i64 / self.align * (ph as i64 / self.align),
                    nx * self.align,
                    ny * self.align,
                ));
            }
        }
        // SAFETY: encode_raw_c populated `nfloats` valid f32s at `rows_out`.
        let rows = unsafe { std::slice::from_raw_parts(rows_out, nfloats as usize) }.to_vec();
        if let Some(dir) = &self.dump {
            dump_sve(dir, im.key, n, nx, ny, self.n_embd, &rows);
        }
        Ok((n, nx, ny, rows))
    }
    fn upload_rows(
        &mut self,
        rows: &[f32],
        n: i64,
        nx: i64,
        ny: i64,
        stream: RawStream,
    ) -> Result<EncodedImage, String> {
        let bytes = std::mem::size_of_val(rows);
        let mut d: *mut c_void = std::ptr::null_mut();
        // SAFETY: plain HIP runtime calls.
        unsafe {
            if hip_sys::hipMalloc(&mut d, bytes) != hip_sys::hipSuccess {
                return Err("native vision: device allocation failed".into());
            }
            self.dev.push(d);
            if stream.is_null() {
                if hip_sys::hipMemcpy(
                    d,
                    rows.as_ptr().cast(),
                    bytes,
                    hip_sys::hipMemcpyHostToDevice,
                ) != hip_sys::hipSuccess
                {
                    return Err("native vision: upload failed".into());
                }
            } else {
                if hip_sys::hipMemcpyAsync(
                    d,
                    rows.as_ptr().cast(),
                    bytes,
                    hip_sys::hipMemcpyHostToDevice,
                    stream as _,
                ) != hip_sys::hipSuccess
                {
                    return Err("native vision: upload failed".into());
                }
                self.host.push(rows.to_vec());
            }
        }
        Ok(EncodedImage {
            rows: d as *const f32,
            n,
            nx,
            ny,
        })
    }
    fn finish_upload(&mut self, stream: RawStream, done: RawEvent) -> Result<(), String> {
        // SAFETY: plain HIP runtime call
        if unsafe { hip_sys::hipEventRecord(done as _, stream as _) } != hip_sys::hipSuccess {
            return Err("native vision: event record failed".into());
        }
        Ok(())
    }
    fn encode(
        &mut self,
        imgs: &[PixelImage],
        stream: RawStream,
        done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String> {
        self.release();
        let mut out = Vec::new();
        for im in imgs {
            let (n, nx, ny, rows) = self.encode_one_host(im)?;
            out.push(self.upload_rows(&rows, n, nx, ny, stream)?);
        }
        self.finish_upload(stream, done)?;
        Ok(out)
    }
    fn geom(&self) -> Option<(i64, i64, i64)> {
        Some((self.align, self.min_tokens, self.max_tokens))
    }
    fn encode_raw(
        &mut self,
        raws: &[RawImage],
        stream: RawStream,
        done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String> {
        self.release();
        let mut out = Vec::new();
        for im in raws {
            let (n, nx, ny, rows) = self.encode_one_raw_host(im)?;
            out.push(self.upload_rows(&rows, n, nx, ny, stream)?);
        }
        self.finish_upload(stream, done)?;
        Ok(out)
    }
    fn release(&mut self) {
        if self.dev.is_empty() {
            return;
        }
        // SAFETY: the engine calls release() after the prompt pass; free waits for the device to
        // finish with the buffers (and with the host staging behind them)
        unsafe {
            hip_sys::hipDeviceSynchronize();
            for d in self.dev.drain(..) {
                hip_sys::hipFree(d);
            }
        }
        self.host.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_takes_frames_raw_and_stays_in_sync() {
        use std::io::BufRead;
        // a pixel request whose frame bytes look like protocol lines, an oversize one, then a plain line
        let mut input = Vec::new();
        input.extend_from_slice(b"GENI 8 img_keys=1 img_px=2x2 @px 1,2\n");
        input.extend_from_slice(b"STOP\nQUIT\n"); // 10 of the 12 frame bytes
        input.extend_from_slice(b"ab");
        input.extend_from_slice(b"GENI 8 img_keys=1 img_px=2049x2048 @px 1\n");
        input.extend(std::iter::repeat_n(0u8, 2049 * 2048 * 3));
        input.extend_from_slice(b"GEN 4 1,2\n");
        let mut r = std::io::BufReader::new(&input[..]);
        let mut got = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            if r.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let l = line.trim_end_matches('\n').to_string();
            let fr = read_frame(&l, &mut r).unwrap();
            got.push((l, fr.map(|f| f.len())));
        }
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].1, Some(12));
        assert_eq!(got[1].1, Some(0)); // over the cap: read and dropped
        assert_eq!(got[2], ("GEN 4 1,2".to_string(), None));
        // the input ends inside a frame: an error (the reader treats it as the end of input)
        let mut short = std::io::BufReader::new(&b"abc"[..]);
        assert!(read_frame("GENI 8 img_px=2x2 @px 1", &mut short).is_err());
    }

    #[test]
    fn img_px_and_frame_length() {
        assert_eq!(
            parse_img_px("4x2,1x1").unwrap(),
            PixelSpec {
                sizes: vec![(4, 2), (1, 1)],
                bytes: 27
            }
        );
        for bad in [
            "", "4x", "x2", "4x2,", "0x5", "4x2x1", "4X2", "-1x2", "65536x1", "4x2;1x1", "a x2",
        ] {
            assert!(parse_img_px(bad).is_none(), "{bad}");
        }
        assert_eq!(
            frame_len("GENI 8 img_keys=ab img_px=4x2 @px 1,2,3"),
            Some(24)
        );
        assert_eq!(
            frame_len("GENI 8 cache=0 img_keys=ab,cd img_px=4x2,2x2 @px 1,2"),
            Some(36)
        );
        assert_eq!(frame_len("GENI 8 /tmp/a.sve 1,2,3"), None); // SVE form
        assert_eq!(frame_len("GENI 8 img_px=4x2 /tmp/a.sve 1,2"), None); // path, not @px
        assert_eq!(frame_len("GEN 8 img_px=4x2 @px 1,2"), None);
        assert_eq!(frame_len("GENI 8 img_px=bad @px 1,2"), None); // malformed: no frame can be framed
        assert_eq!(frame_len("GENI 8 @px 1,2"), None); // no img_px: ERR, no frame
        assert_eq!(
            frame_len("GENI 8 img_px=2048x2048 @px 1"),
            Some(MAX_FRAME_BYTES)
        );
        // the @raw form frames its list of encoded pictures by img_bytes
        assert_eq!(
            frame_len("GENI 8 img_keys=ab,cd img_bytes=100,200 @raw 1,2"),
            Some(300)
        );
        assert_eq!(
            frame_len("GENI 8 img_keys=ab img_bytes=500 img_px=480x320 @raw 1"),
            Some(500)
        ); // prediction rides along
        assert_eq!(frame_len("GENI 8 img_keys=ab @raw 1"), None); // no img_bytes: ERR, no frame
        assert_eq!(frame_len("GENI 8 img_bytes=ab @raw 1"), None); // malformed
                                                                   // BGENI (the batch slot admission) frames identically: this reader runs first, and the
                                                                   // engine's rewrite to GENI happens downstream of the frame it will be handed.
        assert_eq!(
            frame_len("BGENI 0 48 img_keys=ab,cd img_bytes=100,200 @raw 1,2"),
            Some(300)
        );
        assert_eq!(
            frame_len("BGENI 3 8 img_keys=ab img_px=4x2 @px 1,2,3"),
            Some(24)
        );
        assert_eq!(frame_len("BGENI 2 8 /tmp/a.sve 1,2"), None); // SVE path on a slot: no frame
        assert_eq!(
            frame_len("BPREFILL 0 48 img_keys=ab,cd img_bytes=100,200 @raw 1,2"),
            Some(300)
        );
        assert_eq!(frame_len("BPREFILL 2 8 /tmp/a.sve 1,2"), None);
        assert_eq!(parse_img_bytes("10,20"), Some(vec![10, 20]));
        assert_eq!(parse_img_bytes("0"), None);
        assert_eq!(parse_img_bytes(""), None);
    }

    #[test]
    fn vision_row_cache_lru_and_zero_cap() {
        let mut off = VisionRowCache::new(0);
        off.put(1, 2, 2, 1, &[1.0, 2.0]);
        assert!(off.get(1).is_none());

        // Cap = 16 bytes = 4 f32s; each entry is 2 f32s (8 bytes).
        let mut cache = VisionRowCache::new(16);
        cache.put(1, 1, 1, 1, &[1.0, 2.0]);
        cache.put(2, 1, 1, 1, &[3.0, 4.0]);
        // Touch key 1 so key 2 becomes LRU.
        assert_eq!(
            cache.get(1).map(|(n, .., r)| (n, r.to_vec())),
            Some((1, vec![1.0, 2.0]))
        );
        // Inserting key 3 evicts key 2, keeping key 1.
        cache.put(3, 1, 1, 1, &[5.0, 6.0]);
        assert!(cache.get(2).is_none());
        assert_eq!(cache.get(1).map(|(.., r)| r.to_vec()), Some(vec![1.0, 2.0]));
        assert_eq!(cache.get(3).map(|(.., r)| r.to_vec()), Some(vec![5.0, 6.0]));

        // Single oversized entry (> cap) is retained because held.len() == 1.
        cache.put(4, 2, 2, 1, &[10.0; 8]);
        assert!(cache.get(1).is_none());
        assert!(cache.get(3).is_none());
        assert_eq!(cache.get(4).map(|(.., r)| r.len()), Some(8));
    }

    #[test]
    fn vision_row_cache_counts_only_what_the_tower_did_not_do() {
        let mut cache = VisionRowCache::new(64);
        cache.put(7, 1, 1, 1, &[1.0, 2.0]);
        let (bytes, entries, hits) = cache.stats();
        assert_eq!(bytes, 8);
        assert_eq!(entries, 1);
        assert_eq!(hits, 0);
        // A hit is the tower not running: it counts, once per serve.
        assert!(cache.get(7).is_some());
        assert_eq!(cache.stats().2, 1);
        // A miss is not a hit, and peek (the geometry probe) does not claim
        // credit: the wire figure must stay a measurement, not a wish.
        assert!(cache.get(8).is_none());
        assert!(cache.peek(7).is_some());
        assert_eq!(cache.stats().2, 1);
    }

    #[test]
    fn vrow_reporting_turns_on_for_either_measured_claim() {
        // The subprocess encoder's mode: no engine-side tower, but a cache
        // whose footprint is measured - dark reporting would hide a live one.
        let mut cached = VisionRowCache::new(64);
        cached.set_residency(0, 0);
        assert!(cached.wired());

        // A loaded tower turns reporting on even with the cache disabled.
        let mut off = VisionRowCache::new(0);
        assert!(!off.wired());
        off.set_residency(4096, 4608);
        assert!(off.wired());

        // Neither claim: the cache is dark, and absence never reads as zero.
        assert!(!VisionRowCache::new(0).wired());
    }

    #[test]
    fn vision_row_cache_clear_releases_bytes_and_entries() {
        let mut cache = VisionRowCache::new(64);
        cache.put(1, 1, 1, 1, &[1.0, 2.0, 3.0]);
        cache.put(2, 1, 1, 1, &[4.0, 5.0]);
        assert_eq!(cache.stats(), (20, 2, 0));
        assert_eq!(cache.clear(), 20);
        assert_eq!(cache.stats(), (0, 0, 0));
        assert_eq!(cache.clear(), 0);
    }
}
