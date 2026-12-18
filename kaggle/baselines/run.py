"""Kaggle kernel: full baseline grid on both splits, run side by side.

Reads the feature parquets from the yara-seqcredit-features kernel output,
runs src/02_run_baselines.py for the random and ID-order splits in parallel
(each uses 2 threads), then src/03_summarize_baselines.py. Result rows are
written straight to /kaggle/working/results, so a run cut short keeps what
finished, and a rerun given that folder resumes.
"""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

shards = sorted(Path("/kaggle/input").rglob("features/train_*.parquet"))
if not shards:
    sys.exit("feature parquets not found under /kaggle/input")
print(len(shards), "feature shards from", shards[0].parent, "| commit", commit, flush=True)

(SRC / "data").mkdir(exist_ok=True)
(SRC / "data" / "features").symlink_to(shards[0].parent)
(OUT / "results").mkdir(exist_ok=True)
(SRC / "results").symlink_to(OUT / "results")

procs = {}
for split in ("random", "time"):
    log = open(OUT / f"baselines_{split}.log", "w")
    procs[split] = subprocess.Popen([sys.executable, "src/02_run_baselines.py", "--split", split],
                                    cwd=SRC, stdout=log, stderr=subprocess.STDOUT)
codes = {split: p.wait() for split, p in procs.items()}
print("exit codes", codes, flush=True)

subprocess.run([sys.executable, "src/03_summarize_baselines.py"], cwd=SRC, check=True)
if any(codes.values()):
    sys.exit(f"a baseline run failed: {codes}")
