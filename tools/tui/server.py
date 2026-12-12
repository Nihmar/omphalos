"""Spawn and supervise one omph-server (#304).

The rules the process handling follows, learned the hard way during the #287
runs: the child gets its own session, so a `SIGTERM` reaches the whole group;
PR_SET_PDEATHSIG makes the kernel kill it when the TUI dies, whatever killed
the TUI (#347); the TUI always kills what it started (two orphan servers held
12 GB of VRAM each until they were hunted down); the reader decodes bytes it
cannot read instead of dying (a full 64 KiB pipe would block the server's
fprintf); and the queue the reader thread fills is the only thing the UI thread
touches, so nothing is called across threads.

The child's environment starts from the shell's **without any `OMPH_*`**: the
form is the only place those switches come from, so a stale `OMPH_SKIP_ATTN` (or
any other ablation) in the shell cannot silently reach the server, and what the
command preview shows is what runs.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from . import profiles

MOE_MARGIN_GIB = 0.75            # what the engine's auto expert budget leaves free (#495)
MTP_MIB = 352                     # the MTP block's weights
DFLASH_MIB = 1100                 # the DFlash2 drafter's weights (Q4_K_M)


def read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def pdeathsig() -> None:
    """Set PR_SET_PDEATHSIG in the child, before exec: the kernel SIGTERMs it
    when this process dies, SIGKILL of the TUI included (#347). The child is in
    a new session, so the terminal's SIGHUP never reaches it."""
    import ctypes
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG = 1
            return
    except (OSError, AttributeError):
        return
    if os.getppid() == 1:  # the parent died between the fork and the prctl
        os._exit(1)


def other_servers() -> list[int]:
    """Pids of every omph-server process (the caller filters out its own)."""
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry / "comm").read_text().strip() == "omph-server":
                out.append(int(entry.name))
        except OSError:
            continue
    return out


def port_free(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def vram() -> tuple[int | None, int | None]:
    """(used, total) bytes from sysfs, for the estimate in the title bar."""
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        total = read(card / "mem_info_vram_total")
        used = read(card / "mem_info_vram_used")
        if total:
            return (int(used) if used else None, int(total))
    return (None, None)


def free_gib() -> float | None:
    """The card's free VRAM in GiB (None when sysfs says nothing)."""
    used, total = vram()
    if not total:
        return None
    return (total - (used or 0)) / 1024 ** 3


def host_available_gib() -> float | None:
    """MemAvailable in GiB: what the pinned expert copies and caches can use."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except (OSError, ValueError, IndexError):
        pass
    return None


def kv_gib(values: dict) -> float:
    """The KV cache the context asks for, by the family's measured KiB per token
    (qwen4's includes its indexer's pooled keys, #576)."""
    ctx = int(values.get("ctx") or 8192)
    kib = float(profiles.FAMILIES[profiles.family(values.get("model"))]["kib_per_token"])
    return ctx * kib / 1024 ** 2


def resident_gib(values: dict) -> float:
    """The weights that have to be in RAM or VRAM: the .omph's size, less what a
    family keeps in the file and reads on demand (qwen4's per-layer embedding
    table, #573)."""
    model = str(values.get("model") or "")
    path = Path(model)
    total = path.stat().st_size / 1024 ** 3 if model and path.is_file() else 11.3
    keep = profiles.FAMILIES[profiles.family(model)]["resident_gib"]
    return total if keep is None else min(total, float(keep))


def extra_gib(values: dict) -> float:
    """The drafter's weights (the MTP block, or DFlash2's)."""
    extra = 0.0
    if not values.get("no_mtp"):
        extra += MTP_MIB / 1024
    if values.get("dflash"):
        extra += DFLASH_MIB / 1024
    return extra


def vram_estimate(values: dict) -> float:
    """A rough GiB figure for the settings of a form: the weights the card holds,
    the KV the context needs and the drafter. An estimate, not a promise. A MoE
    family fills the card by design (its experts spill to host RAM), so its device
    weights are what is free, less the margin -- `pinned_gib` is the rest."""
    kv, extra = kv_gib(values), extra_gib(values)
    if profiles.moe(values.get("model")):
        free = free_gib()
        return ((free - MOE_MARGIN_GIB) if free else 0.0) + kv + extra
    return resident_gib(values) + kv + extra


def pinned_gib(values: dict) -> float:
    """The host RAM a MoE family pins for the experts that do not fit the card
    (#495, #512): the weights and KV that have nowhere else to be."""
    free = free_gib()
    if free is None:
        return 0.0
    return max(0.0, resident_gib(values) + kv_gib(values) + MOE_MARGIN_GIB + extra_gib(values) - free)


def preflight(values: dict, exclude_pids: Iterable[int] = ()) -> list[tuple[str, str, str]]:
    """(level, label, detail) checks to show before starting: level is
    'ok', 'warn' or 'err'. ``exclude_pids`` are processes that are ours (the app's
    own child), not "another omph-server"."""
    checks: list[tuple[str, str, str]] = []
    model = str(values.get("model") or "")
    if not model:
        checks.append(("err", "model", "no .omph chosen"))
    elif not Path(model).exists():
        checks.append(("err", "model", f"{model} does not exist"))
    elif model.endswith(".gguf"):
        checks.append(("err", "model", "the engine loads .omph only: run omph-convert"))
    else:
        checks.append(("ok", "model", f"{Path(model).name} ({Path(model).stat().st_size / 1024 ** 3:.2f} GiB)"))
    for key, flag in (("dflash", "--dflash"), ("mmproj", "--mmproj")):
        path = str(values.get(key) or "")
        if path and not Path(path).exists():
            checks.append(("err", key, f"{path} does not exist"))
        elif path:
            checks.append(("ok", key, Path(path).name))
    host, port = str(values.get("host") or "127.0.0.1"), int(values.get("port") or 8080)
    checks.append(("ok", "port", f"{host}:{port} free") if port_free(host, port)
                  else ("err", "port", f"{host}:{port} is in use"))
    others = [pid for pid in other_servers() if pid not in set(exclude_pids)]
    checks.append(("warn", "servers", f"another omph-server is running: {others}") if others
                  else ("ok", "servers", "no other omph-server"))
    est = vram_estimate(values)
    used, total = vram()
    if total and profiles.moe(model):
        # a MoE model fits by design: the engine fills the free VRAM and pins
        # the experts that do not fit in host RAM (#495, #512)
        free = (total - (used or 0)) / 1024 ** 3
        pinned = pinned_gib(values)
        avail = host_available_gib()
        level = "warn" if (avail is not None and pinned > avail - 2.0) or pinned > 10 else "ok"
        detail = f"MoE: fills {free:.1f} GiB free, ~{pinned:.1f} GiB of experts pinned in host RAM"
        if avail is not None:
            detail += f" ({avail:.1f} GiB available)"
        checks.append((level, "vram", detail))
    elif total:
        free = (total - (used or 0)) / 1024 ** 3
        level = "err" if est > free else ("warn" if est > free - 0.5 else "ok")
        checks.append((level, "vram", f"est. {est:.1f} GiB, {free:.1f} GiB free of {total / 1024 ** 3:.1f}"))
    else:
        checks.append(("warn", "vram", f"est. {est:.1f} GiB (no sysfs reading)"))
    return checks


class ServerProcess:
    """One child, its lines in a queue, and a stop that cannot leave it behind."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.queue: queue.Queue = queue.Queue()
        self.started_at: float | None = None
        self.argv: list[str] = []
        self.env: dict[str, str] = {}

    def running(self) -> bool:
        proc = self.proc  # stop() runs on a worker thread and clears it (#328)
        return proc is not None and proc.poll() is None

    def start(self, argv: list[str], env: dict[str, str] | None = None) -> None:
        self.stop()
        self.argv = list(argv)
        self.env = dict(env or {})
        full_env = {**{k: v for k, v in os.environ.items() if not k.startswith("OMPH_")}, **self.env}
        self.proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            env=full_env, start_new_session=True, errors="replace",
            # PLW1509: the fork window is real, but the alternative is an orphan
            # holding 12 GB of VRAM when the TUI is SIGKILLed (#347).
            preexec_fn=pdeathsig if sys.platform == "linux" else None,  # noqa: PLW1509
        )
        self.started_at = time.monotonic()
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.queue.put(("started", {"pid": self.proc.pid, "argv": self.argv, "env": self.env}))

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.queue.put(("line", line.rstrip("\n")))
        code = proc.wait()
        self.queue.put(("exit", code))

    def stop(self, timeout: float = 4.0) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            self.proc = None
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        self.proc = None
        self.queue.put(("stopped", {"pid": proc.pid}))

    def send_line(self, line: str) -> None:
        """Feed a line as if the server had printed it (used by --demo)."""
        self.queue.put(("line", line))
