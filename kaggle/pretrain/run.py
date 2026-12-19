"""Kaggle kernel: pretrain the encoder and embed every history (GPU).

Reads the npz files from the sequences kernel output and runs
src/06_pretrain.py with ARGS, which kaggle/push.py sets for each run. The
embeddings folder lands in /kaggle/working/embeddings/<tag>, where grid
kernels read it.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ARGS = ["--split", "random", "--pool", "all"]

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

seqs = sorted(INPUT.rglob("sequences/train_*.npz"))
if not seqs:
    sys.exit("sequence files not found under /kaggle/input")
print(len(seqs), "sequence shards | commit", commit, "| args", ARGS, flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

(SRC / "data").mkdir()
(SRC / "data" / "sequences").symlink_to(seqs[0].parent)
(OUT / "embeddings").mkdir(exist_ok=True)
(SRC / "data" / "embeddings").symlink_to(OUT / "embeddings")
subprocess.run([sys.executable, "src/06_pretrain.py", *ARGS], cwd=SRC, check=True)
