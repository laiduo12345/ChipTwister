"""Fetch pinned public runtime data; weights stay outside source control."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

UPSTREAM_REVISION = "e504793d480b1b975f25258d25939b45c6dbd5a4"
FILES = {
    "deep_cfr_model.npz": "1102326b68da95564de147106612df71cb891b42f0726ba0212d3b9a5bcae295",
    "preflop_equity.npz": "6b3b74778854fcebcd3179753c0252392e5f4118e6b623375c98fafa372863b3",
}


def verify(directory: Path) -> None:
    for name, digest in FILES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Fullhouse artifact checksum mismatch: {name}")


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = directory / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        url = (
            "https://raw.githubusercontent.com/advitrocks9/fullhouse-bot/"
            f"{UPSTREAM_REVISION}/data/{name}"
        )
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Fullhouse download checksum mismatch: {name}")
        temporary = target.with_suffix(".download")
        temporary.write_bytes(data)
        temporary.replace(target)
    verify(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/fullhouse"))
    args = parser.parse_args()
    fetch(args.output)
    print(f"Fullhouse artifacts ready: {args.output}")
