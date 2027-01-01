"""Find, report, and replace a monitor that already owns the dashboard port."""

from __future__ import annotations

from pathlib import Path
import errno
import os
import signal
import socket
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen


def dashboard_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def existing_monitor(host: str, port: int) -> dict[str, object] | None:
    """Return the running NewRL dashboard on this address, if that is what owns it."""
    url = dashboard_url(host, port)
    try:
        with urlopen(url + "/", timeout=1) as response:
            body = response.read(4096).decode("utf-8", "replace")
    except (URLError, TimeoutError, OSError):
        return None
    if "NewRL monitor" not in body:
        return None
    return {"url": url, "pids": listener_pids(port)}


def listener_pids(port: int) -> list[int]:
    found: set[int] = set()
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        fd_dir = pid_dir / "fd"
        try:
            descriptors = list(fd_dir.iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if not target.startswith("socket:["):
                continue
            inode = target[8:-1]
            if inode in _listen_inodes(port):
                found.add(int(pid_dir.name))
                break
    return sorted(found)


def stop_monitor(host: str, port: int, timeout: float = 5) -> None:
    pids = listener_pids(port)
    for pid in pids:
        _terminate_tree(pid)
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if not port_in_use(host, port):
            return
        sleep(0.1)
    for pid in listener_pids(port):
        _kill_tree(pid)
    deadline = monotonic() + 2
    while monotonic() < deadline:
        if not port_in_use(host, port):
            return
        sleep(0.1)
    raise OSError(errno.EADDRINUSE, f"Could not free {host}:{port}")


def bind_error_message(host: str, port: int) -> str:
    existing = existing_monitor(host, port)
    if existing is not None:
        pids = existing["pids"]
        pid_text = ", ".join(str(pid) for pid in pids) if pids else "unknown"
        return (
            f"NewRL monitor already running at {existing['url']} (pid {pid_text}). "
            "Restarting it to pick up code changes."
        )
    return f"Port {host}:{port} is already in use by another process."


def _listen_inodes(port: int) -> set[str]:
    inodes: set[str] = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table.read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[3] != "0A":
                continue
            local_port = int(fields[1].rsplit(":", 1)[1], 16)
            if local_port == port:
                inodes.add(fields[9])
    return inodes


def _terminate_tree(pid: int) -> None:
    for target in _related_pids(pid):
        try:
            os.kill(target, signal.SIGTERM)
        except ProcessLookupError:
            continue


def _kill_tree(pid: int) -> None:
    for target in _related_pids(pid):
        try:
            os.kill(target, signal.SIGKILL)
        except ProcessLookupError:
            continue


def _related_pids(pid: int) -> list[int]:
    related = [pid]
    parent = _parent_pid(pid)
    if parent is not None and _is_monitor_command(parent):
        related.append(parent)
    return related


def _parent_pid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    close = stat.rfind(")")
    if close < 0:
        return None
    fields = stat[close + 2:].split()
    if len(fields) < 2:
        return None
    return int(fields[1])


def _is_monitor_command(pid: int) -> bool:
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode()
    except OSError:
        return False
    return "monitor" in command and "serve" in command
