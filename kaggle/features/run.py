"""Kaggle kernel: build per-history features for all Alfa shards.

Clones the repo, runs src/01_build_features.py, and leaves the feature
parquets in /kaggle/working/features, where the baselines kernel reads them.
Needs internet on (Hugging Face download, about 8.3 GB, never kept).
"""
import shutil
import subprocess
from pathlib import Path

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")


def sh(*cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


sh("git", "clone", "--depth", "1", REPO, str(SRC))
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")
print("commit", commit, flush=True)

sh("python", "src/01_build_features.py", cwd=SRC)
shutil.copytree(SRC / "data" / "features", OUT / "features")
shutil.rmtree(SRC)
