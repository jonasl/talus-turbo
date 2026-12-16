#!/usr/bin/env python3
"""mem_split - reconcile a running talus instance's memory, side by side.

The Serving pane's Footprint line prices the engine+server hold by category and leaves an
`other` residual; this tool measures the same instance from /proc and diffs the two, so the
residual gets named instead of guessed at.  For each process it reports the VmRSS split
(anon / file / shmem), locked and swapped bytes, and the GTT/VRAM resident figure (the same
fdinfo/kfd probe the engine's own `footprint_mib=` uses), then - when the server's status
endpoint answers - the reported footprint buckets against those measurements, best-effort
split into device-side and host/file-side reconciliation.  Finally it lists the process's
top memory mappings by resident bytes, grouped by file, so unexplained anon/GTT can be
traced to concrete regions.

  python3 tools/mem_split.py                       # auto-find talus-server + its talus-cli child
  python3 tools/mem_split.py --engine-pid 911625 --server-pid 911443 --port 8081
  python3 tools/mem_split.py --no-status           # /proc only, no server needed

Read-only: it opens /proc and one HTTP GET.  The smaps walk of a large engine takes a few
seconds; everything else is instant.
"""

import argparse
import glob
import json
import os
import re
import sys
import urllib.request

KIB = 1024


def gib(n):
    return f"{n / (1024.0 ** 3):.1f}G"


def mib(n):
    return f"{n / (1024.0 ** 2):.0f}M"


# ---------------------------------------------------------------- /proc/status

STATUS_KEYS = ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmSwap", "VmLib",
               "VmData", "VmPin", "Threads")


def read_status(pid):
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            k = line.split(":", 1)[0]
            if k in STATUS_KEYS or k == "Name":
                parts = line.split()
                out[k] = int(parts[1]) * KIB if k != "Name" else parts[1].strip()
    return out


def find_pids():
    """The newest talus-server and its talus-cli engine child, by /proc comm."""
    servers, engines = [], []
    for d in glob.glob("/proc/[0-9]*"):
        pid = int(d.rsplit("/", 1)[1])
        try:
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
            with open(f"/proc/{pid}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if comm == "talus-server":
            servers.append((pid, os.stat(d).st_mtime, ppid))
        elif comm == "talus-cli":
            engines.append((pid, os.stat(d).st_mtime, ppid))
    server = max(servers)[0] if servers else None
    child = [e for e in engines if server is not None and e[2] == server]
    engine = max(child or engines)[0] if (child or engines) else None
    return engine, server


# ---------------------------------------------------------------- GTT probe

def parse_size(tok):
    """`1234`, `1234kB`, `512MiB`, `2GiB`, `4096B` -> bytes (mirrors probe_mem_figures)."""
    tok = tok.strip()
    m = re.match(r"^(\d+)\s*([A-Za-z]*)$", tok)
    if not m:
        return 0
    n, unit = int(m.group(1)), m.group(2)
    scale = {"": 1, "B": 1, "KiB": KIB, "kB": KIB, "MiB": KIB ** 2, "GiB": KIB ** 3}.get(unit)
    return n * scale if scale else 0


def gtt_bytes_fdinfo(pid):
    """Sum of amdgpu GTT resident per DRM client (max across each client's fds), anon included."""
    per_client = {}
    anon = 0
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            with open(fd) as f:
                lines = f.read()
        except OSError:
            continue
        if not re.search(r"drm-driver:\s*amdgpu\b", lines):
            continue
        cid = re.search(r"drm-client-id:\s+(\d+)", lines)
        res = re.search(r"drm-resident-gtt:\s+(\S+(?:\s*\w+)?)", lines)
        mem = re.search(r"drm-memory-gtt:\s+(\S+(?:\s*\w+)?)", lines)
        gtt = parse_size(res.group(1)) if res else (parse_size(mem.group(1)) if mem else 0)
        if cid:
            per_client[int(cid.group(1))] = max(per_client.get(int(cid.group(1)), 0), gtt)
        else:
            anon += gtt
    return anon + sum(per_client.values()), per_client


def gtt_bytes_kfd(pid):
    """Fallback: the kfd sysfs VRAM figure for this process's APU (gpu_id 0)."""
    topo = "/sys/class/kfd/kfd/topology/nodes"
    if not os.path.isdir(topo):
        return None
    for node in sorted(os.listdir(topo)):
        try:
            with open(f"{topo}/{node}/properties") as f:
                props = f.read()
            m = re.search(r"local_mem_size\s+(\d+)", props)
            if not (m and int(m.group(1)) == 0):   # only the APU's own node
                continue
            with open(f"{topo}/{node}/gpu_id") as f:
                gpu = int(f.read())
            if gpu != 0:
                continue
            with open(f"/sys/class/kfd/kfd/proc/{pid}/vram_{gpu}") as f:
                return int(f.read()) // KIB * KIB
        except (OSError, ValueError):
            continue
    return None


# ---------------------------------------------------------------- smaps

def top_mappings(pid, n):
    """Resident bytes grouped by mapping target, largest first."""
    groups = {}
    cur_name, cur_rss, cur_locked = None, 0, 0

    def flush():
        if cur_name is not None:
            g = groups.setdefault(cur_name, [0, 0])
            g[0] += cur_rss
            g[1] += cur_locked

    try:
        with open(f"/proc/{pid}/smaps") as f:
            for line in f:
                if line.startswith(("Size:", "KernelPage", "VmFlags", "THPeligible",
                                    "ProtectionKey", "AnonHugePages", "ShmemPmdMapped",
                                    "FilePmdMapped", "Rss", "Locked", "Referenced",
                                    "Anonymous", "LazyFree", "ShmemHugePages",
                                    "Writeback", "Swap", "PageTable")):
                    k, _, v = line.partition(":")
                    if k == "Rss":
                        cur_rss += int(v.split()[0]) * KIB
                    elif k == "Locked":
                        cur_locked += int(v.split()[0]) * KIB
                elif "-" in line.split()[0] and len(line.split()) >= 5:
                    flush()
                    parts = line.split(maxsplit=5)
                    cur_name = parts[5].strip() if len(parts) > 5 else "[anon]"
                    cur_rss, cur_locked = 0, 0
        flush()
    except OSError as e:
        print(f"mem_split: smaps unreadable ({e})", file=sys.stderr)
        return []
    return sorted(groups.items(), key=lambda kv: -kv[1][0])[:n]


# ---------------------------------------------------------------- status endpoint

def fetch_footprint(host, port, api_key):
    url = f"http://{host}:{port}/v1/talus/status"
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("x-api-key", api_key)
    with urllib.request.urlopen(req, timeout=5) as r:
        doc = json.load(r)
    return doc.get("footprint") or {}


# ---------------------------------------------------------------- report

DEVICE_BUCKETS = ("expert_cache_bytes", "kv_bytes", "mtp_bytes", "dflash_bytes",
                  "slot_session_bytes", "vision_tower_bytes", "vision_rows_bytes")
HOST_BUCKETS = ("weights_bytes", "experts_host_bytes", "ple_bytes", "file_pages_bytes",
                "conv_cache_bytes")


def report_proc(label, pid):
    st = read_status(pid)
    gtt, _ = gtt_bytes_fdinfo(pid)
    if gtt == 0:
        gtt = gtt_bytes_kfd(pid) or 0
    rss = st["VmRSS"]
    print(f"{label} {pid} ({st['Name']}):")
    print(f"  VmRSS {gib(rss)}  = anon {gib(st['RssAnon'])} + file {gib(st['RssFile'])}"
          f" + shmem {gib(st['RssShmem'])}")
    print(f"  locked {gib(st['VmLck'])}  swapped {gib(st['VmSwap'])}  libs(VmLib) {mib(st['VmLib'])}"
          f"  data {gib(st['VmData'])}  threads {st['Threads']}")
    print(f"  GTT/VRAM resident {gib(gtt)}   -> RSS+GTT {gib(rss + gtt)}")
    return {"rss": rss, "anon": st["RssAnon"], "file": st["RssFile"], "shmem": st["RssShmem"],
            "locked": st["VmLck"], "swap": st["VmSwap"], "gtt": gtt}


def report_status(fp, eng, srv):
    if not fp:
        print("status: no footprint object reported")
        return
    total = fp.get("total_bytes")
    engine = fp.get("engine_bytes")
    server = fp.get("server_bytes")
    other = fp.get("other_bytes") or 0
    buckets = {k: v for k, v in fp.items() if k.endswith("_bytes") and k not in
               ("total_bytes", "engine_bytes", "server_bytes", "other_bytes")}
    bsum = sum(v for v in buckets.values() if v)
    print(f"status footprint: total {gib(total)} = engine {gib(engine)} + server {mib(server)}")
    named = ", ".join(f"{k[:-6]} {gib(v)}" for k, v in sorted(buckets.items()) if v)
    print(f"  buckets: {named}")
    print(f"  other {gib(other)}   (Σbuckets {gib(bsum)} + other {gib(other)} ="
          f" {gib(bsum + other)})")
    if engine is not None:
        meas = eng["rss"] + eng["gtt"]
        print(f"  cross-check: measured engine RSS+GTT {gib(meas)} vs reported {gib(engine)}"
              f"  (delta {gib(abs(meas - engine))})")
    dev = sum(buckets.get(k, 0) for k in DEVICE_BUCKETS)
    host = sum(buckets.get(k, 0) for k in HOST_BUCKETS)
    print(f"  reconciliation (best-effort):")
    print(f"    device-side buckets {gib(dev)} vs measured GTT {gib(eng['gtt'])}"
          f"  -> unexplained GTT {gib(max(0, eng['gtt'] - dev))}")
    host_rss = eng["anon"] + eng["shmem"]
    print(f"    host-side buckets {gib(host)} (weights+ple+experts+conv+files) vs"
          f" anon+shmem {gib(host_rss)} + file {gib(eng['file'])}"
          f" = {gib(host_rss + eng['file'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--engine-pid", type=int, help="talus-cli engine pid (default: auto)")
    p.add_argument("--server-pid", type=int, help="talus-server pid (default: auto)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY"),
                   help="status API key (default: $STRATA_API_KEY)")
    p.add_argument("--top", type=int, default=12, help="mappings to list per process")
    p.add_argument("--no-status", action="store_true", help="skip the /v1/talus/status diff")
    a = p.parse_args()

    engine, server = find_pids()
    engine = a.engine_pid or engine
    server = a.server_pid or server
    if not engine and not server:
        print("mem_split: no talus-server / talus-cli process found; pass --engine-pid"
              " / --server-pid", file=sys.stderr)
        return 1

    m = {}
    for label, pid in (("engine", engine), ("server", server)):
        if pid:
            print(f"== {label} ==")
            m[label] = report_proc(label, pid)
            gtt_total, per_client = gtt_bytes_fdinfo(pid)
            if per_client and len(per_client) > 1:
                top = sorted(per_client.items(), key=lambda kv: -kv[1])[:6]
                detail = ", ".join(f"client {c}: {gib(b)}" for c, b in top)
                print(f"  GTT by DRM client ({len(per_client)}): {detail}")
            print()

    if not a.no_status and server:
        try:
            fp = fetch_footprint(a.host, a.port, a.api_key)
        except Exception as e:
            print(f"status: {a.host}:{a.port} unreachable ({e}); /proc figures above stand",
                  file=sys.stderr)
        else:
            print("== reported footprint vs measured ==")
            report_status(fp, m.get("engine", {"rss": 0, "gtt": 0, "anon": 0, "shmem": 0,
                                               "file": 0}), m.get("server"))
            print()

    for label, pid in (("engine", engine), ("server", server)):
        if not pid:
            continue
        print(f"== top mappings, {label} {pid} ==")
        for name, (rss, locked) in top_mappings(pid, a.top):
            lock = f"  locked {gib(locked)}" if locked else ""
            print(f"  {gib(rss):>8}{lock}  {name}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())