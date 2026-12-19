"""Kaggle kernel: build truncated transaction sequences for all Alfa shards.

Clones the repo, runs src/05_build_sequences.py, and leaves the npz files in
/kaggle/working/sequences, where the pretrain kernel reads them. Needs
internet on (Hugging Face download, about 8.3 GB, never kept).
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")
print("commit", commit, flush=True)

(SRC / "data").mkdir()
(OUT / "sequences").mkdir(exist_ok=True)
(SRC / "data" / "sequences").symlink_to(OUT / "sequences")
subprocess.run([sys.executable, "src/05_build_sequences.py"], cwd=SRC, check=True)
shutil.rmtree(SRC)
