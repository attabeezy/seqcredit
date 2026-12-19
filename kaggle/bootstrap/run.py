"""Kaggle kernel: analyses that need the saved grid predictions.

Inputs: the grid kernel outputs (attached in kernel-metadata.json), whose
results/predictions/ folders are gathered into one folder of links. Runs
src/07_paired_bootstrap.py (with ARGS) and src/08_calibration.py, which write
paired_bootstrap.csv and the calibration files to results/.
"""
import os
import subprocess
import sys
from pathlib import Path

ARGS = []

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

preds = SRC / "predictions_in"
preds.mkdir()
for f in sorted(INPUT.rglob("predictions/*.parquet")):
    link = preds / f.name
    if link.exists():
        sys.exit(f"duplicate prediction file across inputs: {f.name}")
    link.symlink_to(f)
print("commit", commit, "| prediction files:", len(list(preds.iterdir())), flush=True)
env = {**os.environ, "SEQCREDIT_ROOT": str(OUT)}
subprocess.run([sys.executable, "src/07_paired_bootstrap.py", "--predictions", str(preds), *ARGS],
               cwd=SRC, check=True, env=env)
subprocess.run([sys.executable, "src/08_calibration.py", "--predictions", str(preds)],
               cwd=SRC, check=True, env=env)
