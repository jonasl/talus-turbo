//! Same-box co-residency peer auto-discovery mesh & cooperative memory budget coordinator.
//!
//! Each `talus-server` instance with `coresidency.enabled = true` registers in a shared peer
//! directory (`$TALUS_PEERS_DIR`, else `$XDG_RUNTIME_DIR/talus/peers`, else
//! `/tmp/opencode/talus-peers-$UID`) using:
//! - `peer_<pid>_<instance>.lock` held with `flock(LOCK_EX | LOCK_NB)` for crash-safe liveness,
//! - `peer_<pid>_<instance>.json` atomically rewritten on lease renewal,
//! - `peer_<pid>_<instance>.sock` Unix-domain RPC listener serving `peer_stats`,
//!   `budget_request`, and `budget_released` one-line JSON messages.
//!
//! On low memory headroom before request admission, the coordinator probes peers (50 ms timeout),
//! ranks donors **idle-first -> lowest priority**, and issues `budget_request` (500 ms timeout)
//! asking each donor's engine to run `SHRINK <remaining_bytes>` until the deficit is covered.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::engine::Engine;
use crate::json::JsonValue;

// ============================================================================
// POSIX flock(2) + poll(2) + getuid(2)
// ============================================================================

const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;
const POLLIN: i16 = 0x001;
const POLLOUT: i16 = 0x004;

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
    fn poll(fds: *mut PollFd, nfds: u64, timeout_ms: i32) -> i32;
    fn getuid() -> u32;
}

fn poll_fd(fd: i32, events: i16, deadline: Instant) -> io::Result<bool> {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Ok(false);
        }
        let ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(i32::MAX as u128) as i32;
        let mut pfd = PollFd {
            fd,
            events,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd, 1, ms.max(1)) };
        if rc > 0 {
            return Ok(true);
        }
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() != ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
}

/// Non-blocking line read bounded by `deadline` (UTF-8 safe, max 64 KiB).
fn read_line_bounded(stream: &mut UnixStream, deadline: Instant) -> io::Result<String> {
    let mut out = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if !poll_fd(stream.as_raw_fd(), POLLIN, deadline)? {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "peer socket read timed out",
            ));
        }
        match stream.read(&mut byte) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "peer closed connection",
                ));
            }
            Ok(_) if byte[0] == b'\n' => break,
            Ok(_) => {
                if out.len() >= 64 * 1024 {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "peer line exceeds 64 KiB",
                    ));
                }
                out.push(byte[0]);
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => {}
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    String::from_utf8(out).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

/// Non-blocking full write bounded by `deadline`.
fn write_all_bounded(stream: &mut UnixStream, data: &[u8], deadline: Instant) -> io::Result<()> {
    let mut sent = 0usize;
    while sent < data.len() {
        match stream.write(&data[sent..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "peer socket write stalled",
                ));
            }
            Ok(n) => sent += n,
            Err(ref e) if e.kind() == ErrorKind::Interrupted => {}
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                if !poll_fd(stream.as_raw_fd(), POLLOUT, deadline)? {
                    return Err(io::Error::new(
                        ErrorKind::TimedOut,
                        "peer socket write timed out",
                    ));
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

// ============================================================================
// Priority, PeerInfo & Registry
// ============================================================================

/// Default advertisement lease TTL: advertisements older than this are reaped as stale.
pub const DEFAULT_LEASE_TTL: Duration = Duration::from_secs(30);
/// Fast stats probe timeout.
const PROBE_TIMEOUT: Duration = Duration::from_millis(50);
/// Budget shrink RPC timeout (long enough for an in-flight prefill/decode slice to yield and
/// physically unmap multi-GiB VMM expert/KV chunks via KFD ioctls).
const SHRINK_RPC_TIMEOUT: Duration = Duration::from_millis(2500);
/// Listener per-client read/write deadline so a stalled client cannot block the RPC thread.
const LISTENER_IO_TIMEOUT: Duration = Duration::from_millis(200);

/// Donor priority ordered `Low < Normal < High` (lower-priority peers donate first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Priority {
    Low,
    #[default]
    Normal,
    High,
}

impl Priority {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Normal => "normal",
            Self::High => "high",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "low" => Self::Low,
            "high" => Self::High,
            _ => Self::Normal,
        }
    }
}

impl fmt::Display for Priority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One peer's persisted advertisement (`peer_<pid>_<instance>.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerInfo {
    pub pid: u32,
    pub instance: u32,
    pub port: u16,
    pub model: String,
    pub priority: Priority,
    pub ts_ms: u64,
}

impl PeerInfo {
    fn to_json_string(&self) -> String {
        JsonValue::obj(vec![
            ("pid", JsonValue::from(self.pid)),
            ("instance", JsonValue::from(self.instance)),
            ("port", JsonValue::from(self.port as u64)),
            ("model", JsonValue::from(self.model.as_str())),
            ("priority", JsonValue::from(self.priority.as_str())),
            ("ts_ms", JsonValue::from(self.ts_ms)),
        ])
        .to_json_string()
    }

    fn from_json(text: &str) -> Option<Self> {
        let v = JsonValue::parse(text).ok()?;
        Some(Self {
            pid: v.get_u64("pid")? as u32,
            instance: v.get_u64("instance")? as u32,
            port: v.get_u64("port")? as u16,
            model: v.get_str("model")?.to_string(),
            priority: Priority::parse(v.get_str("priority").unwrap_or("normal")),
            ts_ms: v.get_u64("ts_ms")?,
        })
    }

    pub fn key(&self) -> (u32, u32) {
        (self.pid, self.instance)
    }
}

static INSTANCE_SEQ: AtomicU32 = AtomicU32::new(0);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

/// Resolves the peers directory: `$TALUS_PEERS_DIR`, else `$XDG_RUNTIME_DIR/talus/peers`,
/// else `/tmp/opencode/talus-peers-$UID`.
pub fn default_peers_dir() -> PathBuf {
    if let Ok(d) = std::env::var("TALUS_PEERS_DIR") {
        let t = d.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("talus").join("peers");
        }
    }
    let uid = unsafe { getuid() };
    PathBuf::from(format!("/tmp/opencode/talus-peers-{uid}"))
}

fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)?;
    fs::rename(&tmp, path)
}

/// Active peer registration holding a persistent `flock(LOCK_EX | LOCK_NB)` lease file descriptor.
pub struct Registration {
    dir: PathBuf,
    pid: u32,
    instance: u32,
    port: u16,
    model: String,
    priority: Priority,
    ts_ms: AtomicU64,
    /// Persistent exclusive flock fd (replaced in-place if a reaper removed the `.lock` path).
    lease: Mutex<File>,
}

impl Registration {
    pub fn info(&self) -> PeerInfo {
        PeerInfo {
            pid: self.pid,
            instance: self.instance,
            port: self.port,
            model: self.model.clone(),
            priority: self.priority,
            ts_ms: self.ts_ms.load(Ordering::Relaxed),
        }
    }

    fn json_path(&self) -> PathBuf {
        self.dir
            .join(format!("peer_{}_{}.json", self.pid, self.instance))
    }

    fn lock_path(&self) -> PathBuf {
        self.dir
            .join(format!("peer_{}_{}.lock", self.pid, self.instance))
    }

    /// Refreshes the advertisement timestamp and heals a missing `.lock` file without dropping the flock.
    pub fn renew(&self) -> io::Result<()> {
        if !self.lock_path().exists() {
            let file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(self.lock_path())?;
            if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
                *self.lease.lock().unwrap() = file;
            }
        }
        self.ts_ms.store(now_ms(), Ordering::Relaxed);
        write_atomic(&self.json_path(), &self.info().to_json_string())
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.json_path());
        let _ = fs::remove_file(self.lock_path());
    }
}

/// Peer discovery, flock lease registry, stale reaping, and Unix-socket RPC transport.
pub struct PeerRegistry {
    dir: PathBuf,
    lease_ttl: Duration,
    self_key: Mutex<Option<(u32, u32)>>,
}

impl PeerRegistry {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            lease_ttl: DEFAULT_LEASE_TTL,
            self_key: Mutex::new(None),
        }
    }

    pub fn with_lease_ttl(mut self, ttl: Duration) -> Self {
        self.lease_ttl = ttl;
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn register(
        &self,
        port: u16,
        model: &str,
        priority: Priority,
    ) -> io::Result<Arc<Registration>> {
        fs::create_dir_all(&self.dir)?;
        let instance = INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let pid = std::process::id();
        let lock_path = self.dir.join(format!("peer_{pid}_{instance}.lock"));
        let _ = fs::remove_file(&lock_path);
        let lease = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&lock_path)?;
        if unsafe { flock(lease.as_raw_fd(), LOCK_EX | LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let reg = Arc::new(Registration {
            dir: self.dir.clone(),
            pid,
            instance,
            port,
            model: model.to_string(),
            priority,
            ts_ms: AtomicU64::new(now_ms()),
            lease: Mutex::new(lease),
        });
        write_atomic(&reg.json_path(), &reg.info().to_json_string())?;
        *self.self_key.lock().unwrap() = Some((pid, instance));
        Ok(reg)
    }

    pub fn list_peers(&self) -> Vec<PeerInfo> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return out;
        };
        for ent in entries.flatten() {
            let path = ent.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                if let Some(info) = PeerInfo::from_json(&text) {
                    out.push(info);
                }
            }
        }
        out.sort_by_key(|p| (p.priority, p.pid, p.instance));
        out
    }

    pub fn reap_stale(&self) -> Vec<PeerInfo> {
        let now = now_ms();
        let self_key = *self.self_key.lock().unwrap();
        let mut reaped = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return reaped;
        };
        for ent in entries.flatten() {
            let path = ent.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            let Some(info) = PeerInfo::from_json(&text) else {
                continue;
            };
            if self_key == Some(info.key()) {
                continue;
            }
            let expired = now.saturating_sub(info.ts_ms) > self.lease_ttl.as_millis() as u64;
            let gone = !pid_alive(info.pid) || Self::lock_abandoned(&self.dir, &info);
            if expired || gone {
                reaped.push(info.clone());
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(self.lock_path_for(&info));
                let _ = fs::remove_file(self.socket_path(&info));
            }
        }
        reaped
    }

    fn lock_abandoned(dir: &Path, info: &PeerInfo) -> bool {
        let path = dir.join(format!("peer_{}_{}.lock", info.pid, info.instance));
        let Ok(file) = OpenOptions::new().write(true).open(&path) else {
            return now_ms().saturating_sub(info.ts_ms) > 1_000;
        };
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        rc == 0
    }

    fn lock_path_for(&self, info: &PeerInfo) -> PathBuf {
        self.dir
            .join(format!("peer_{}_{}.lock", info.pid, info.instance))
    }

    pub fn socket_path(&self, info: &PeerInfo) -> PathBuf {
        self.dir
            .join(format!("peer_{}_{}.sock", info.pid, info.instance))
    }

    pub fn spawn_listener(
        &self,
        info: &PeerInfo,
        handler: impl Fn(&str) -> String + Send + Sync + 'static,
    ) -> io::Result<ListenerHandle> {
        let path = self.socket_path(info);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::remove_file(&path);
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        let handler = Arc::new(handler);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let join = std::thread::Builder::new()
            .name("talus-peers-rpc".into())
            .spawn(move || {
                while !thread_stop.load(Ordering::Relaxed) {
                    if !poll_fd(
                        listener.as_raw_fd(),
                        POLLIN,
                        Instant::now() + Duration::from_millis(100),
                    )
                    .unwrap_or(false)
                    {
                        continue;
                    }
                    let Ok((mut stream, _)) = listener.accept() else {
                        continue;
                    };
                    if stream.set_nonblocking(true).is_err() {
                        continue;
                    }
                    let read_dl = Instant::now() + LISTENER_IO_TIMEOUT;
                    let Ok(line) = read_line_bounded(&mut stream, read_dl) else {
                        continue;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let mut resp = handler(trimmed);
                    resp.push('\n');
                    let write_dl = Instant::now() + LISTENER_IO_TIMEOUT;
                    let _ = write_all_bounded(&mut stream, resp.as_bytes(), write_dl);
                }
                let _ = fs::remove_file(&path);
            })?;
        Ok(ListenerHandle {
            stop,
            join: Some(join),
        })
    }
}

pub struct ListenerHandle {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl ListenerHandle {
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ListenerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Sends one JSON line to `socket` and reads the reply line under a shared deadline.
pub fn rpc_call(socket: &Path, request: &str, timeout: Duration) -> io::Result<String> {
    let deadline = Instant::now() + timeout;
    let mut stream = UnixStream::connect(socket)?;
    stream.set_nonblocking(true)?;
    let mut framed = Vec::with_capacity(request.len() + 1);
    framed.extend_from_slice(request.as_bytes());
    framed.push(b'\n');
    write_all_bounded(&mut stream, &framed, deadline)?;
    read_line_bounded(&mut stream, deadline)
}

// ============================================================================
// Coordinator + ShrinkHook + Headroom Probe
// ============================================================================

/// Reclaimable bytes reported per major cache/pool class in `peer_stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimableByClass {
    pub kv_idle: u64,
    pub conv_cache: u64,
    pub expert_cache: u64,
    pub vision_cache: u64,
    pub snapshots: u64,
}

impl ReclaimableByClass {
    pub fn total(self) -> u64 {
        self.kv_idle
            .saturating_add(self.conv_cache)
            .saturating_add(self.expert_cache)
            .saturating_add(self.vision_cache)
            .saturating_add(self.snapshots)
    }
}

/// Shrinks this server's engine when a peer asks for budget. Returns exact freed bytes.
pub trait ShrinkHook: Send + Sync {
    fn shrink(&self, target_bytes: u64) -> u64;

    /// Class-filtered shrink (`classes` CSV; `""` = all classes in `SHED_ORDER`).
    fn shrink_classes(&self, target_bytes: u64, classes: &str) -> u64 {
        let _ = classes;
        self.shrink(target_bytes)
    }

    /// Live reclaimable bytes per major class.
    fn reclaimable_by_class(&self) -> ReclaimableByClass {
        ReclaimableByClass {
            expert_cache: self.shrinkable_bytes_hint(),
            ..ReclaimableByClass::default()
        }
    }

    /// Best-effort estimate of reclaimable cache/pool bytes (0 when unknown or unloaded).
    fn shrinkable_bytes_hint(&self) -> u64 {
        0
    }
}

/// Real engine shrink hook: sends `SHRINK <target_bytes> [classes]` to the local `Engine`.
pub struct EngineShrinkHook(pub Arc<dyn Engine>);

impl ShrinkHook for EngineShrinkHook {
    fn shrink(&self, target_bytes: u64) -> u64 {
        self.0.shrink_cache(target_bytes, "").unwrap_or(0)
    }

    fn shrink_classes(&self, target_bytes: u64, classes: &str) -> u64 {
        self.0.shrink_cache(target_bytes, classes).unwrap_or(0)
    }

    fn reclaimable_by_class(&self) -> ReclaimableByClass {
        if !self.0.is_loaded() {
            return ReclaimableByClass::default();
        }
        let kv_idle = self
            .0
            .kv_pool()
            .and_then(|p| p.resident_mib)
            .or_else(|| {
                self.0
                    .info_value("kv_pool_mib")
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .unwrap_or(0)
            .saturating_mul(1024 * 1024);
        let mem = self.0.mem_report();
        let conv_cache = mem.as_ref().map(|r| r.get("conv_cache")).unwrap_or(0);
        // Only count physically reclaimable VMM bytes (`expert_reclaimable`), never monolithic
        // non-VMM arenas from startup `INFO expert_cache_mib`.
        let expert_cache = mem
            .as_ref()
            .map(|r| r.get("expert_reclaimable"))
            .unwrap_or(0);
        let vision_cache = self
            .0
            .vision_rowcache()
            .map(|v| v.row_bytes)
            .unwrap_or(0);
        let snapshots = mem.as_ref().map(|r| r.get("snapshots")).unwrap_or(0);
        ReclaimableByClass {
            kv_idle,
            conv_cache,
            expert_cache,
            vision_cache,
            snapshots,
        }
    }

    fn shrinkable_bytes_hint(&self) -> u64 {
        self.reclaimable_by_class().total()
    }
}

/// No-op hook for isolated unit tests.
#[derive(Debug, Default)]
pub struct NoopShrink;

impl ShrinkHook for NoopShrink {
    fn shrink(&self, _target_bytes: u64) -> u64 {
        0
    }
}

/// One mesh peer as surfaced in `/v1/talus/status`.
#[derive(Clone, Debug)]
pub struct PeerEntry {
    pub pid: u32,
    pub instance: u32,
    pub port: u16,
    pub model: String,
    pub priority: Priority,
}

impl PeerEntry {
    fn from_info(info: &PeerInfo) -> Self {
        Self {
            pid: info.pid,
            instance: info.instance,
            port: info.port,
            model: info.model.clone(),
            priority: info.priority,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("pid", JsonValue::from(self.pid)),
            ("instance", JsonValue::from(self.instance)),
            ("port", JsonValue::from(self.port as u64)),
            ("model", JsonValue::from(self.model.as_str())),
            ("priority", JsonValue::from(self.priority.as_str())),
        ])
    }
}

/// Snapshot of the peer mesh + cooperative memory counters (`/v1/talus/status` & Prometheus).
#[derive(Clone, Debug)]
pub struct PeerTopology {
    pub self_pid: u32,
    pub self_instance: u32,
    pub self_model: String,
    pub self_priority: Priority,
    pub busy: bool,
    pub peers: Vec<PeerEntry>,
    pub reclaimed_bytes: u64,
    pub requests_sent: u64,
    pub budget_received_bytes: u64,
}

impl PeerTopology {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("enabled", JsonValue::Bool(true)),
            ("pid", JsonValue::from(self.self_pid)),
            ("instance", JsonValue::from(self.self_instance)),
            ("model", JsonValue::from(self.self_model.as_str())),
            ("priority", JsonValue::from(self.self_priority.as_str())),
            ("busy", JsonValue::Bool(self.busy)),
            (
                "peers",
                JsonValue::Array(self.peers.iter().map(PeerEntry::to_json).collect()),
            ),
            ("reclaimed_bytes", JsonValue::from(self.reclaimed_bytes)),
            ("requests_sent", JsonValue::from(self.requests_sent)),
            (
                "budget_received_bytes",
                JsonValue::from(self.budget_received_bytes),
            ),
        ])
    }
}

/// Reads effective `MemAvailable` bytes, subtracting `TALUS_MEM_PRESSURE_SIM_MIB` if configured
/// (for deterministic Tier-1 / Tier-2 co-residency tests without pushing the host near OOM).
pub fn effective_mem_available_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail_kb: Option<u64> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_ascii_whitespace().next()?.parse::<u64>().ok();
            break;
        }
    }
    let avail = avail_kb?.saturating_mul(1024);
    let sim_mib = std::env::var("TALUS_MEM_PRESSURE_SIM_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    Some(avail.saturating_sub(sim_mib.saturating_mul(1024 * 1024)))
}

struct Inner {
    hook: Arc<dyn ShrinkHook>,
    gen_in_flight: Arc<AtomicUsize>,
    busy_override: AtomicBool,
    reclaimed: AtomicU64,
    requests_sent: AtomicU64,
    budget_received: AtomicU64,
}

impl Inner {
    fn is_busy(&self) -> bool {
        self.busy_override.load(Ordering::Relaxed) || self.gen_in_flight.load(Ordering::Acquire) > 0
    }
}

pub struct CoordinatorConfig {
    pub peers_dir: Option<PathBuf>,
    pub model: String,
    pub port: u16,
    pub priority: Priority,
    pub min_headroom_bytes: u64,
    pub gen_in_flight: Arc<AtomicUsize>,
}

/// Live co-residency mesh coordinator owned by `ServiceState`.
pub struct Coordinator {
    registry: PeerRegistry,
    registration: Arc<Registration>,
    listener: Mutex<Option<ListenerHandle>>,
    renew_stop: Arc<AtomicBool>,
    renew_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    min_headroom_bytes: u64,
    inner: Arc<Inner>,
}

impl Coordinator {
    /// Registers in the resolved peers directory and starts the RPC listener + renewal thread.
    /// Returns `Err` instead of panicking so `talus-server` degrades cleanly if the socket dir fails.
    pub fn start(cfg: CoordinatorConfig, hook: Arc<dyn ShrinkHook>) -> io::Result<Arc<Self>> {
        let dir = cfg.peers_dir.unwrap_or_else(default_peers_dir);
        Self::start_in_full(
            dir,
            &cfg.model,
            cfg.port,
            cfg.priority,
            cfg.min_headroom_bytes,
            cfg.gen_in_flight,
            hook,
        )
    }

    /// Convenience constructor for tests (explicit peers dir, fresh in-flight counter).
    pub fn start_in(
        dir: PathBuf,
        model: &str,
        port: u16,
        priority: Priority,
        hook: Arc<dyn ShrinkHook>,
    ) -> io::Result<Arc<Self>> {
        Self::start_in_full(
            dir,
            model,
            port,
            priority,
            8 * 1024 * 1024 * 1024,
            Arc::new(AtomicUsize::new(0)),
            hook,
        )
    }

    fn start_in_full(
        dir: PathBuf,
        model: &str,
        port: u16,
        priority: Priority,
        min_headroom_bytes: u64,
        gen_in_flight: Arc<AtomicUsize>,
        hook: Arc<dyn ShrinkHook>,
    ) -> io::Result<Arc<Self>> {
        let registry = PeerRegistry::new(dir);
        let registration = registry.register(port, model, priority)?;
        let info = registration.info();
        let inner = Arc::new(Inner {
            hook,
            gen_in_flight,
            busy_override: AtomicBool::new(false),
            reclaimed: AtomicU64::new(0),
            requests_sent: AtomicU64::new(0),
            budget_received: AtomicU64::new(0),
        });

        let l_inner = inner.clone();
        let l_model = info.model.clone();
        let l_prio = info.priority;
        let listener = registry.spawn_listener(&info, move |req_line| {
            let parsed = JsonValue::parse(req_line).ok();
            match parsed.as_ref().and_then(|v| v.get_str("kind")) {
                Some("peer_stats") => {
                    let rc = l_inner.hook.reclaimable_by_class();
                    let total_r = l_inner.hook.shrinkable_bytes_hint();
                    JsonValue::obj(vec![
                        ("kind", JsonValue::from("peer_stats")),
                        ("model", JsonValue::from(l_model.as_str())),
                        ("priority", JsonValue::from(l_prio.as_str())),
                        ("busy", JsonValue::Bool(l_inner.is_busy())),
                        ("shrinkable_bytes", JsonValue::from(total_r)),
                        (
                            "reclaimable_classes",
                            JsonValue::obj(vec![
                                ("kv_idle", JsonValue::from(rc.kv_idle)),
                                ("conv_cache", JsonValue::from(rc.conv_cache)),
                                ("expert_cache", JsonValue::from(rc.expert_cache)),
                                ("vision_cache", JsonValue::from(rc.vision_cache)),
                                ("snapshots", JsonValue::from(rc.snapshots)),
                            ]),
                        ),
                    ])
                    .to_json_string()
                }
                Some("budget_request") => {
                    let target = parsed
                        .as_ref()
                        .and_then(|v| v.get_u64("target_bytes"))
                        .unwrap_or(0);
                    let classes = parsed
                        .as_ref()
                        .and_then(|v| v.get_str("classes"))
                        .unwrap_or("");
                    let freed = l_inner.hook.shrink_classes(target, classes);
                    l_inner.reclaimed.fetch_add(freed, Ordering::Relaxed);
                    JsonValue::obj(vec![
                        ("kind", JsonValue::from("budget_released")),
                        ("ok", JsonValue::Bool(true)),
                        ("freed_bytes", JsonValue::from(freed)),
                    ])
                    .to_json_string()
                }
                Some("budget_released") => JsonValue::obj(vec![
                    ("kind", JsonValue::from("ack")),
                    ("ok", JsonValue::Bool(true)),
                ])
                .to_json_string(),
                _ => JsonValue::obj(vec![
                    ("kind", JsonValue::from("error")),
                    ("ok", JsonValue::Bool(false)),
                ])
                .to_json_string(),
            }
        })?;

        let renew_stop = Arc::new(AtomicBool::new(false));
        let r_stop = renew_stop.clone();
        let r_reg = registration.clone();
        let join = std::thread::Builder::new()
            .name("talus-coresidency-renew".into())
            .spawn(move || {
                let period = DEFAULT_LEASE_TTL / 3;
                let tick = Duration::from_millis(100);
                while !r_stop.load(Ordering::Relaxed) {
                    let mut slept = Duration::ZERO;
                    while slept < period && !r_stop.load(Ordering::Relaxed) {
                        std::thread::sleep(tick);
                        slept += tick;
                    }
                    if r_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if r_reg.renew().is_err() {
                        break;
                    }
                }
            })
            .ok();

        Ok(Arc::new(Self {
            registry,
            registration,
            listener: Mutex::new(Some(listener)),
            renew_stop,
            renew_thread: Mutex::new(join),
            min_headroom_bytes,
            inner,
        }))
    }

    pub fn set_busy(&self, busy: bool) {
        self.inner.busy_override.store(busy, Ordering::Relaxed);
    }

    pub fn renew(&self) -> io::Result<()> {
        self.registration.renew()
    }

    pub fn topology(&self) -> PeerTopology {
        self.registry.reap_stale();
        let me = self.registration.info();
        PeerTopology {
            self_pid: me.pid,
            self_instance: me.instance,
            self_model: me.model.clone(),
            self_priority: me.priority,
            busy: self.inner.is_busy(),
            peers: self
                .registry
                .list_peers()
                .into_iter()
                .filter(|p| p.key() != (me.pid, me.instance))
                .map(|p| PeerEntry::from_info(&p))
                .collect(),
            reclaimed_bytes: self.inner.reclaimed.load(Ordering::Relaxed),
            requests_sent: self.inner.requests_sent.load(Ordering::Relaxed),
            budget_received_bytes: self.inner.budget_received.load(Ordering::Relaxed),
        }
    }

    /// Checks effective `MemAvailable` against `min_headroom_bytes + needed_bytes`; if below
    /// headroom, asks idle/lower-priority peers to shrink by the deficit. Returns bytes freed.
    pub fn ensure_admission_headroom(&self, needed_bytes: u64) -> u64 {
        let Some(avail) = effective_mem_available_bytes() else {
            return 0;
        };
        let want_floor = self.min_headroom_bytes.saturating_add(needed_bytes);
        if avail >= want_floor {
            return 0;
        }
        let deficit = want_floor.saturating_sub(avail);
        self.request_budget(deficit)
    }

    /// Probes peers (50 ms), ranks donors idle-first then lowest priority, and sends
    /// `budget_request` (500 ms) for the remaining deficit until `target_bytes` is covered.
    pub fn request_budget(&self, target_bytes: u64) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        self.registry.reap_stale();
        let me = self.registration.info();
        let mut candidates: Vec<(PeerInfo, bool, u64)> = Vec::new();
        for peer in self.registry.list_peers() {
            if peer.key() == (me.pid, me.instance) {
                continue;
            }
            let req =
                JsonValue::obj(vec![("kind", JsonValue::from("peer_stats"))]).to_json_string();
            let (busy, shrinkable) =
                match rpc_call(&self.registry.socket_path(&peer), &req, PROBE_TIMEOUT) {
                    Ok(resp) => match JsonValue::parse(&resp) {
                        Ok(v) => (
                            v.get_bool("busy").unwrap_or(false),
                            v.get_u64("shrinkable_bytes").unwrap_or(0),
                        ),
                        Err(_) => (false, 0),
                    },
                    Err(_) => continue,
                };
            candidates.push((peer, busy, shrinkable));
        }
        candidates.sort_by_key(|(p, busy, shrinkable)| {
            (*busy, p.priority, std::cmp::Reverse(*shrinkable))
        });

        let mut freed_total = 0u64;
        for (peer, _, _) in candidates {
            if freed_total >= target_bytes {
                break;
            }
            let remaining = target_bytes.saturating_sub(freed_total);
            let req = JsonValue::obj(vec![
                ("kind", JsonValue::from("budget_request")),
                ("target_bytes", JsonValue::from(remaining)),
            ])
            .to_json_string();
            self.inner.requests_sent.fetch_add(1, Ordering::Relaxed);
            if let Ok(resp) = rpc_call(&self.registry.socket_path(&peer), &req, SHRINK_RPC_TIMEOUT)
            {
                if let Some(freed) = JsonValue::parse(&resp)
                    .ok()
                    .and_then(|v| v.get_u64("freed_bytes"))
                {
                    freed_total = freed_total.saturating_add(freed);
                    self.inner
                        .budget_received
                        .fetch_add(freed, Ordering::Relaxed);
                }
            }
        }
        freed_total
    }

    pub fn shutdown(&self) {
        if let Some(mut h) = self.listener.lock().unwrap().take() {
            h.shutdown();
        }
        self.renew_stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.renew_thread.lock().unwrap().take() {
            let _ = j.join();
        }
    }
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockShrink {
        freed: u64,
        seen: Mutex<Vec<u64>>,
    }

    impl ShrinkHook for MockShrink {
        fn shrink(&self, target_bytes: u64) -> u64 {
            self.seen.lock().unwrap().push(target_bytes);
            self.freed.min(target_bytes)
        }
    }

    fn tmpdir(name: &str) -> PathBuf {
        let leaf = format!("tsc-{name}-{}", std::process::id());
        let mut base = std::env::temp_dir();
        if base.join(&leaf).join("peers").as_os_str().len() >= 75 {
            base = PathBuf::from("/tmp");
        }
        let dir = base.join(leaf);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn peer_registration_reap_heal_and_subtractive_budget_request() {
        let dir = tmpdir("mesh");
        let hook_b = Arc::new(MockShrink {
            freed: 1500,
            seen: Mutex::new(vec![]),
        });
        let hook_c = Arc::new(MockShrink {
            freed: 3000,
            seen: Mutex::new(vec![]),
        });

        let a = Coordinator::start_in(
            dir.clone(),
            "model-a",
            18080,
            Priority::Normal,
            Arc::new(NoopShrink),
        )
        .unwrap();
        let b = Coordinator::start_in(dir.clone(), "model-b", 18081, Priority::Low, hook_b.clone())
            .unwrap();
        let c = Coordinator::start_in(
            dir.clone(),
            "model-c",
            18082,
            Priority::Normal,
            hook_c.clone(),
        )
        .unwrap();

        assert_eq!(a.topology().peers.len(), 2);

        // Renew after lock file deletion must retain the flock (no dropped File bug).
        let b_lock = dir.join(format!(
            "peer_{}_{}.lock",
            b.registration.info().pid,
            b.registration.info().instance
        ));
        fs::remove_file(&b_lock).unwrap();
        b.renew().unwrap();
        assert!(b_lock.exists());
        assert!(a.registry.reap_stale().is_empty(), "healed lock stays held");

        // Request 4000 bytes: low-priority B gets asked for 4000, gives 1500;
        // normal-priority C gets asked ONLY for the remaining 2500 (not full 4000!).
        let freed = a.request_budget(4000);
        assert_eq!(freed, 4000);
        assert_eq!(*hook_b.seen.lock().unwrap(), vec![4000]);
        assert_eq!(*hook_c.seen.lock().unwrap(), vec![2500]);
        assert_eq!(b.topology().reclaimed_bytes, 1500);
        assert_eq!(c.topology().reclaimed_bytes, 2500);
        assert_eq!(a.topology().budget_received_bytes, 4000);
        assert_eq!(a.topology().requests_sent, 2);

        a.shutdown();
        b.shutdown();
        c.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn busy_peers_rank_after_idle_peers() {
        let dir = tmpdir("busy-rank");
        let hook_low = Arc::new(MockShrink {
            freed: 4096,
            seen: Mutex::new(vec![]),
        });
        let hook_high = Arc::new(MockShrink {
            freed: 4096,
            seen: Mutex::new(vec![]),
        });
        let a = Coordinator::start_in(
            dir.clone(),
            "req",
            18090,
            Priority::Normal,
            Arc::new(NoopShrink),
        )
        .unwrap();
        let low = Coordinator::start_in(
            dir.clone(),
            "low-busy",
            18091,
            Priority::Low,
            hook_low.clone(),
        )
        .unwrap();
        let high = Coordinator::start_in(
            dir.clone(),
            "high-idle",
            18092,
            Priority::High,
            hook_high.clone(),
        )
        .unwrap();

        // Mark low-priority peer busy: idle high-priority peer donates first!
        low.set_busy(true);
        let freed = a.request_budget(2048);
        assert_eq!(freed, 2048);
        assert_eq!(*hook_high.seen.lock().unwrap(), vec![2048]);
        assert!(hook_low.seen.lock().unwrap().is_empty());

        a.shutdown();
        low.shutdown();
        high.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }
}
