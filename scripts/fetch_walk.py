"""Fetch only the public Unitree G1 walking files, verify and cache locally."""

import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "276801e46c5d433564f24658bac64f254b7d2d4b"
URL = "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/" + REV
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime/unitree"


def valid(path, digest):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def fetch(row):
    digest, name = row.split()
    out = CACHE / name
    if valid(out, digest):
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", name, flush=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        part = Path(temp) / "download"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--max-time",
                "600",
                f"{URL}/{name}",
                "-o",
                str(part),
            ],
            check=True,
        )
        if not valid(part, digest):
            raise RuntimeError(f"SHA-256 mismatch for {name}")
        part.replace(out)


if __name__ == "__main__":
    rows = (ROOT / "scripts/unitree.sha256").read_text().splitlines()
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, rows))
    print(f"Verified {len(rows)} files in {CACHE}")
