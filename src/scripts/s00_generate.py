"""Step 0: generate data/yara_telecel_dump.csv.gz with the frozen generator.

Checks the frozen inputs and generator sources against src/configs/accepted_dataset.json,
writes the simulated event file byte-reproducibly (gzip mtime 0), and accepts it only if
its SHA-256 equals the accepted dataset's. An existing file is verified, not rebuilt.
Fails closed: a mismatch raises and leaves no file behind.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
import gzip
import hashlib
import io
import json
import os

from common import contract, relocate
from experiment_v2 import ROOT, generate

ACCEPTED = ROOT / "src/configs/accepted_dataset.json"
EVENT_COLUMNS = ["borrower_id", "event_id", "day", "phase", "amount", "loan_id",
                 "category", "raw_type", "is_incoming", "counterparty"]
PROVENANCE_COLUMNS = ["contract_hash", "input_hash", "generator_hash"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sources(accepted: dict) -> None:
    """Raise if any frozen input or generator source differs from the accepted record."""
    expected = {v["path"]: v["sha256"] for v in accepted["inputs"].values()}
    expected.update(accepted["generator_sources"])
    for rel, digest in expected.items():
        if sha256(ROOT / relocate(rel)) != digest:
            raise ValueError(f"Frozen file changed: {rel}")


def write(path: Path, contract: dict, identity: dict[str, str]) -> int:
    """Generate every borrower into a gzip CSV at path; return the borrower count."""
    total = contract["dataset"]["borrowers"]
    done = 0
    with path.open("wb") as binary, \
            gzip.GzipFile(filename="", fileobj=binary, mode="wb", compresslevel=6, mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS + PROVENANCE_COLUMNS, lineterminator="\n")
        writer.writeheader()

        def save(events: list[dict]) -> None:
            nonlocal done
            writer.writerows({**event, **identity} for event in events)
            done += 1
            if done % 5000 == 0:
                print(f"Generated {done:,}/{total:,} borrowers", flush=True)

        generate(contract, event_sink=save)
    return done


def main() -> Path:
    accepted = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    verify_sources(accepted)
    path = ROOT / accepted["dataset"]["path"]
    target = accepted["dataset"]["sha256"]
    if path.exists():
        if sha256(path) != target:
            raise ValueError(f"{path} does not match the accepted dataset; move it aside to regenerate")
        print(f"Ready: {path} (matches accepted SHA-256)")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        n = write(temporary, contract(), accepted["dataset_identity"])
        if sha256(temporary) != target:
            raise ValueError("Generated file does not match the accepted dataset")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Built: {path} ({n:,} borrowers, matches accepted SHA-256)")
    return path


if __name__ == "__main__":
    main()
