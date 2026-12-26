"""Run the same synthetic benchmark in independent CPU and CUDA processes."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time


def run(device, dest):
    command = [sys.executable, str(Path(__file__).with_name("bench_v100.py")),
               "--device", device, "--genes", "1000", "--cells", "5000",
               "--n-nets", "3", "--skip-randomized", "--output", str(dest)]
    samples = []
    monitor = None
    if device == "cuda" and shutil.which("nvidia-smi"):
        monitor = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)

        def read():
            for line in monitor.stdout:
                if line.strip().isdigit():
                    samples.append((time.time(), int(line)))

        thread = threading.Thread(target=read)
        thread.start()
    try:
        subprocess.run(command, check=True)
    finally:
        if monitor:
            monitor.terminate()
            monitor.wait()
            thread.join()
    data = json.loads(dest.with_suffix(".json").read_text(encoding="utf8"))
    size = data["sizes"][0]
    row = {k: v for k, v in size.items() if k.startswith(("e2e_", "peak_"))}
    if samples:
        window = [v for ts, v in samples if size["start_e2e"] <= ts <= size["end_e2e"]]
        row["gpu0_samples_pct"] = window
        row["gpu0_mean_pct"] = statistics.mean(window) if window else None
    return row


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", PYTHONUTF8="1")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i in range(3):
        for device in ("cpu", "cuda"):
            key = f"{device}_{i}"
            rows[key] = run(device, folder / key)
            (folder / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
