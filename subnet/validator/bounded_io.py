"""Bounded capture of a sandbox output stream to disk (ORO-1414, Follow-up 1).

A misbehaving agent can emit unbounded stdout/stderr. The validator captures
that output to a host file, so the sandbox's own cgroup limits do not apply and
a single run can fill the host disk (the kevgol incident: ~14 GiB to one
``sandbox_stdout.log``). ``drain_capped`` keeps at most ``max_bytes`` on disk
while still reading the source to EOF, so the child never blocks on a full pipe.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Callable

from src.agent.sandbox_executor import (
    MAX_SANDBOX_OUTPUT_BYTES as MAX_SANDBOX_OUTPUT_BYTES,
    open_regular_file,
)

logger = logging.getLogger(__name__)

_DEFAULT_CHUNK_SIZE = 64 * 1024
_MARKER_ROOM = 1024  # drain_capped's truncation marker follows the capped bytes


def read_regular_file(
    path: str | os.PathLike, max_bytes: int, *, single_link: bool = False
) -> bytes:
    """Read a sandbox output file, bounded to ``max_bytes``."""
    with open_regular_file(path, max_bytes, single_link=single_link) as source:
        content = source.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"{path} exceeds {max_bytes} bytes")
    return content


def append_attempt(
    earlier: str | os.PathLike, later: str | os.PathLike, max_bytes: int
) -> None:
    """Append a re-run's output file ``later`` to the run's own ``earlier``.

    Both live in directories the sandbox can write, so neither is trusted: each is
    read without following links or blocking (a FIFO, a symlink or an oversized
    file reads as nothing), and the merged bytes go to a new file this process
    creates, then replace ``earlier``. Writing through ``earlier`` itself would
    follow an agent-planted link as root.
    """

    def read(path) -> bytes:
        try:
            return read_regular_file(path, max_bytes)
        except (OSError, ValueError):
            return b""

    extra = read(later)
    if not extra:
        return
    body = read(earlier)
    if body and not body.endswith(b"\n"):
        body += b"\n"
    merged = os.path.join(
        os.path.dirname(earlier) or ".", f".merge-{uuid.uuid4().hex}"
    )
    try:
        fd = os.open(
            merged, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644
        )
        with os.fdopen(fd, "wb") as out:
            out.write(body + extra)
        os.replace(merged, earlier)
    except OSError:
        logger.warning("could not merge re-run output into %s", earlier)
        try:
            os.unlink(merged)
        except OSError:
            pass


class RunStoppedEarly(RuntimeError):
    """The caller cancelled a running sandbox after a terminal run condition."""


class SandboxResourceExceeded(RunStoppedEarly):
    """The sandbox wrote past its per-evaluation disk budget and was killed."""


def fs_free(path: Path) -> tuple[int, int]:
    """Return (free bytes, free inodes) of the filesystem holding *path*."""
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize, st.f_favail


def make_fs_usage_guard(
    path: Path, *, max_bytes: int, max_inodes: int
) -> Callable[[], str | None]:
    """Build a guard that reports a reason once the run consumes too much disk.

    It compares the free space and free inodes of the filesystem under *path*
    against a baseline taken now (before the sandbox starts), so it catches disk
    used through any path the sandbox writes — including files it unlinks while
    still writing to them, directory floods, and special files, none of which a
    name-based directory walk would see. ``statvfs`` is a single syscall, so the
    caller can poll this every loop. The measure is filesystem-wide, so other
    writers to the same filesystem during the run (notably the validator's own
    capped capture logs) count toward the budget; the budget leaves room for
    them and still sits far below a host's free space.
    """
    try:
        base_bytes, base_inodes = fs_free(path)
    except OSError:
        base_bytes = base_inodes = None

    def guard() -> str | None:
        # Never raise: run_capped calls this inside its poll loop, where an
        # exception would skip killing the child and could wedge the reader join.
        # A measurement error just means no verdict this round.
        if base_bytes is None:
            return None
        try:
            free_bytes, free_inodes = fs_free(path)
        except OSError:
            return None
        used_bytes = base_bytes - free_bytes
        used_inodes = base_inodes - free_inodes
        if used_bytes > max_bytes:
            return (
                f"run consumed {used_bytes} bytes of disk, over the {max_bytes} limit"
            )
        if used_inodes > max_inodes:
            return f"run consumed {used_inodes} inodes, over the {max_inodes} limit"
        return None

    return guard


def drain_capped(
    src: BinaryIO,
    dst: BinaryIO,
    max_bytes: int,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> int:
    """Copy ``src`` to ``dst``, writing at most ``max_bytes`` of content.

    Reads ``src`` to EOF regardless of the cap (draining) so the producer is
    never blocked by a full pipe. If the source exceeds ``max_bytes``, a
    truncation marker noting how many bytes were dropped is appended to ``dst``.

    Returns the total number of bytes read from ``src``.
    """
    total = 0
    written = 0
    while True:
        chunk = src.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if written < max_bytes:
            to_write = min(len(chunk), max_bytes - written)
            dst.write(chunk[:to_write])
            written += to_write

    if total > max_bytes:
        dropped = total - max_bytes
        dst.write(
            f"\n...[output truncated: capped at {max_bytes} bytes, "
            f"dropped {dropped} bytes]\n".encode()
        )
    return total


def read_text_lossy(path: Path, max_bytes: int) -> str:
    """Read a log captured by ``run_capped`` with the same ``max_bytes``.

    An agent can emit arbitrary bytes, so a plain ``Path.read_text()`` can raise
    ``UnicodeDecodeError`` and lose the very stderr/stdout we want for debugging.
    Invalid bytes are replaced instead of raising. A log that is not a plain
    file within the cap is reported rather than read.
    """
    try:
        content = read_regular_file(path, max_bytes + _MARKER_ROOM)
    except (OSError, ValueError) as exc:
        return f"[unreadable sandbox log: {type(exc).__name__}]"
    return content.decode(errors="replace")


def _open_capture(path: str, flags: int) -> int:
    # Capture only into a plain file that only the validator can read or write.
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)


def run_capped(
    cmd: list[str],
    *,
    stdout_path: Path,
    stderr_path: Path,
    max_bytes: int,
    timeout: float,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    stop_event: threading.Event | None = None,
    size_guard: Callable[[], str | None] | None = None,
) -> int:
    """Run ``cmd``, capturing stdout/stderr to files each capped at ``max_bytes``.

    Drop-in for ``subprocess.run(cmd, stdout=f, stderr=f, timeout=...)`` that
    bounds how much reaches disk. Reader threads drain both pipes concurrently
    (so the child never blocks on a full pipe and stdout/stderr can't deadlock).
    Raises ``subprocess.TimeoutExpired`` and kills the child on timeout, matching
    ``subprocess.run``. Returns the child's exit code.
    """
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Once Popen succeeds the child is running; any failure before we normally
    # return (e.g. opening the cap files raises ENOSPC — the very disk-full case
    # this guards against) must still kill it, or we leak an undrained, unwaited
    # process whose pipe eventually fills and blocks.
    try:
        with (
            open(stdout_path, "wb", opener=_open_capture) as out_file,
            open(stderr_path, "wb", opener=_open_capture) as err_file,
        ):
            assert proc.stdout is not None and proc.stderr is not None
            readers = [
                threading.Thread(
                    target=drain_capped,
                    args=(pipe, dst, max_bytes),
                    kwargs={"chunk_size": chunk_size},
                    daemon=True,
                )
                for pipe, dst in ((proc.stdout, out_file), (proc.stderr, err_file))
            ]
            for t in readers:
                t.start()
            try:
                if stop_event is None and size_guard is None:
                    proc.wait(timeout=timeout)
                else:

                    def _stop(exc: BaseException) -> None:
                        proc.kill()
                        proc.wait()
                        raise exc

                    deadline = time.monotonic() + timeout
                    while proc.poll() is None:
                        if stop_event is not None and stop_event.is_set():
                            _stop(
                                RunStoppedEarly(
                                    "sandbox stopped after terminal run condition"
                                )
                            )
                        reason = size_guard() if size_guard is not None else None
                        if reason is not None:
                            _stop(SandboxResourceExceeded(reason))
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd, timeout)
                        if stop_event is not None:
                            stop_event.wait(min(0.25, remaining))
                        else:
                            time.sleep(min(0.25, remaining))
            except subprocess.TimeoutExpired:
                # Kill BEFORE joining: the readers only reach EOF once the child
                # exits, so joining a live child would deadlock.
                proc.kill()
                proc.wait()
                raise
            finally:
                # The child owns the only write ends of these pipes, so once it
                # exits (or is killed above) the reads hit EOF and the threads
                # finish; join before the dest files close. daemon=True keeps a
                # wedged reader from blocking interpreter shutdown as a backstop.
                for t in readers:
                    t.join()
    except BaseException:
        # Reached if the cap files fail to open before any reader starts (no
        # readers to join), or re-raised from the timeout path above (child
        # already dead, so kill/wait are no-ops). Either way, never leak the
        # child.
        proc.kill()
        proc.wait()
        raise
    if size_guard is not None:
        reason = size_guard()
        if reason is not None:
            raise SandboxResourceExceeded(reason)
    return proc.returncode
