"""Write the final BF16 comparison after the paired evaluation exits."""

import os
from pathlib import Path
import select
import subprocess
import sys

out = Path.home() / "odp-tb21-gsq-iq2-xs-refresh"
if not (out / "report.txt").exists():
    pid = int(sys.argv[1])
    fd = os.pidfd_open(pid)
    if b"after_training.py" not in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
        raise RuntimeError("Unexpected evaluation supervisor")
    print("Waiting on the paired evaluation supervisor", pid, flush=True)
    select.select([fd], [], [])
    os.close(fd)
if not (out / "report.txt").is_file():
    raise RuntimeError("Evaluation ended without a final report")
subprocess.run([sys.executable, Path(__file__).with_name("compare_bf16.py")], check=True)
