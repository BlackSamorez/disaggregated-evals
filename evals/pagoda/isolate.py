"""Restrict the Pi process and its child tools to trial files and the local gateway (Linux Landlock ABI 6)."""

import ctypes
import os
from pathlib import Path
import sys


def restrict(port, run, here):
    libc = ctypes.CDLL(None, use_errno=True)

    def check(rc):
        if rc < 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
        return rc

    # landlock_create_ruleset, landlock_add_rule, landlock_restrict_self
    create, add, apply = 444, 445, 446
    if check(libc.syscall(create, 0, 0, 1)) < 6:
        raise RuntimeError("Linux Landlock ABI 6 or newer required")
    read = 1 | 4 | 8  # execute, read file, read directory
    access = (1 << 15) - 1
    attrs = (ctypes.c_uint64 * 3)(access, 3, 3)  # filesystem, TCP bind/connect, IPC scopes
    fd = check(libc.syscall(create, ctypes.byref(attrs), ctypes.sizeof(attrs), 0))

    def allow(path, mask):
        path = Path(path)
        if path.exists():
            obj = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                if not path.is_dir():
                    mask &= 1 | 2 | 4 | (1 << 14)
                rule = (ctypes.c_uint64 * 2)(mask, obj)
                check(libc.syscall(add, fd, 1, ctypes.byref(rule), 0))
            finally:
                os.close(obj)

    for path in (
        "/usr",
        "/lib",
        "/lib64",
        "/bin",
        "/etc/ssl/openssl.cnf",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/dev/urandom",
        "/dev/random",
        "/proc/self",
        "/proc/meminfo",
        "/sys/devices/system/cpu",
        here / "agent.mjs",
        here / "node_modules",
        here / "package.json",
        here / "prompt.txt",
        here / ".venv",
    ):
        allow(path, read)
    allow("/dev/null", 2 | 4)
    allow(run, access)
    tcp = (ctypes.c_uint64 * 2)(2, port)
    check(libc.syscall(add, fd, 2, ctypes.byref(tcp), 0))
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    check(libc.syscall(apply, fd, 0))
    os.close(fd)


if __name__ == "__main__":
    port, run, *cmd = sys.argv[1:]
    restrict(int(port), Path(run), Path(__file__).resolve().parent)
    os.execv(cmd[0], cmd)
