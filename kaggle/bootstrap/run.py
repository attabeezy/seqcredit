"""Kaggle kernel: paired bootstrap over the saved grid predictions.

Inputs: the grid kernel outputs (attached in kernel-metadata.json), whose
results/predictions/ folders are gathered into one folder of links for
src/07_paired_bootstrap.py. Writes results/paired_bootstrap.csv.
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
subprocess.run([sys.executable, "src/07_paired_bootstrap.py", "--predictions", str(preds), *ARGS],
               cwd=SRC, check=True, env={**os.environ, "SEQCREDIT_ROOT": str(OUT)})
