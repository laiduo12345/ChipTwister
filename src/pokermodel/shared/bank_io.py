"""Deck fingerprints and atomic training bank persistence."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from pokermodel.rules import CARD_INDEX

KINDS = ("FOLD", "CHECK", "CALL", "BET", "RAISE")


def atomic_json(path, value):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


FAMILY = ((2,), (3, 4, 5), (6,), (7, 8, 9))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_array(path, array):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.save(file, array, allow_pickle=False)
    temporary.replace(path)


def apportion(count, shares):
    exact = np.asarray(shares, dtype=float)
    exact *= count / exact.sum()
    base = exact.astype(int)
    base[np.argsort(base - exact, kind="stable")[: count - base.sum()]] += 1
    return base


def deck_fingerprint(cards):
    binary = bytes(CARD_INDEX[card] for card in cards)
    return int.from_bytes(hashlib.blake2b(binary, digest_size=8).digest(), "little") >> 1


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
