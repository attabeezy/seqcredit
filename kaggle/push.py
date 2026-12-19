"""Push one of the kernels in kaggle/, optionally as a named variant.

A variant gets its own Kaggle kernel (id and title end in -<name>), a module
level variable in run.py replaced (ARGS for pretrain, JOBS for grid), and
extra kernel outputs attached as inputs. The repo copy is never modified.

    python kaggle/push.py sequences
    python kaggle/push.py pretrain --name random-pall --set 'ARGS=["--split","random","--pool","all"]'
    python kaggle/push.py grid --name coles-random-pall \
        --sources attabeezy/yara-seqcredit-pretrain-random-pall \
        --set 'JOBS=[["--split","random","--features-dir","data/embeddings/coles_random_pall","--tag","coles_random_pall"]]'

Add --dry-run to print the generated run.py header and metadata without pushing.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--name", default=None)
    ap.add_argument("--sources", default="", help="comma-separated kernel slugs to attach")
    ap.add_argument("--set", action="append", default=[], help="VAR=JSON for run.py")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(HERE / args.kernel, tmp, dirs_exist_ok=True)
        meta = json.loads((tmp / "kernel-metadata.json").read_text())
        if args.name:
            meta["id"] += f"-{args.name}"
            meta["title"] += f"-{args.name}"
        meta["kernel_sources"] += [s for s in args.sources.split(",") if s]
        (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

        code = (tmp / "run.py").read_text()
        for item in args.set:
            var, value = item.split("=", 1)
            value = repr(json.loads(value))
            code, n = re.subn(rf"^{var} = .*$", lambda m: f"{var} = {value}", code, flags=re.M)
            if n != 1:
                raise SystemExit(f"{var} not found exactly once in {args.kernel}/run.py")
        (tmp / "run.py").write_text(code)

        if args.dry_run:
            print(json.dumps(meta, indent=2))
            print("\n".join(l for l in code.splitlines() if re.match(r"^[A-Z_]+ = ", l)))
            return
        subprocess.run(["kaggle", "kernels", "push", "-p", str(tmp)], check=True)


if __name__ == "__main__":
    main()
