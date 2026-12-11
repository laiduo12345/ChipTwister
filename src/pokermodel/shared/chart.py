"""Frozen preflop chart conversion and matching."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokermodel.rules import CARD_INDEX as CARD

from .game import CLASSES, COMBOS

ROOT_VERSION = "chiproots-v1"


FILES = {
    "range_v2_blueprint.index.json": (
        "5671fa8b95d1b09b78b06d416e3c318c27a1cd825563c71c7b6cdf0b95a624ef"
    ),
    "range_v2_preflop_policy.npy": (
        "a3eef8037efbf0a0bb782f650345bb3df927225de54f151a0c7a2ff8ba388c58"
    ),
}


POSITIONS = {
    "headsup": ("SB", "BB"),
    "spin": ("BTN", "SB", "BB"),
    "sixmax": ("UTG", "MP", "CO", "BTN", "SB", "BB"),
}


def import_tables(source, dest):
    """Keep the policy in its original order and verify suit symmetry before compression."""
    for name, digest in FILES.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized frozen preflop input: {name}")
    index = json.loads((source / next(iter(FILES))).read_bytes())
    original = np.load(source / "range_v2_preflop_policy.npy", allow_pickle=False)
    if [(CARD[a], CARD[b]) for a, b in index["combos"]] != list(map(tuple, COMBOS)):
        raise ValueError("Source card order mismatch")
    first = [np.flatnonzero(CLASSES == i)[0] for i in range(169)]
    compact = original[:, :, first]
    if not np.array_equal(original, compact[:, :, CLASSES]):
        raise ValueError("Suit-dependent preflop table cannot use class compression")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            nodes=json.dumps(index["policyNodes"]),
            policy=compact,
            sources=json.dumps(FILES, sort_keys=True),
            version=ROOT_VERSION,
        )
    dest.with_suffix(".tmp").replace(dest)


def normalize(history, family):
    out, entered = [], set()
    for pos, kind, size in history:
        if kind == "fold" and (not out or (family == "sixmax" and pos not in entered)):
            continue
        if kind in ("call", "raise"):
            entered.add(pos)
        out.append((pos, kind, size))
    return tuple(out)


@lru_cache(maxsize=16384)
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        nxt = [i + 1]
        for j, y in enumerate(b):
            nxt.append(min(nxt[-1] + 1, row[j + 1] + 1, row[j] + (x != y)))
        row = nxt
    return row[-1]


def positions(n):
    if n < 4:
        return POSITIONS["headsup" if n == 2 else "spin"]
    mids = {
        4: (),
        5: ("MP",),
        6: ("UTG", "MP"),
        7: ("UTG", "MP", "MP"),
        8: ("UTG", "UTG", "MP", "MP"),
        9: ("UTG", "UTG", "MP", "MP", "MP"),
    }
    return ("BTN", "SB", "BB", *mids[n], "CO")


class Roots:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["version"]) != ROOT_VERSION or json.loads(str(data["sources"])) != FILES:
                raise ValueError("Wrong preflop data version")
            self.nodes = json.loads(str(data["nodes"]))
            self.freq = data["policy"].astype(np.float32)
        self.tables = {}
        for i, node in enumerate(self.nodes):
            family, depth = node["family"], node["stackBb"]
            hist = normalize(
                [
                    (
                        a["position"],
                        "raise" if a["kind"] == "all-in" else a["kind"],
                        depth * 100 if a["kind"] == "all-in" else a.get("sizeBbHundredths", 0),
                    )
                    for a in node["history"]
                ],
                family,
            )
            self.tables.setdefault((family, depth), []).append((i, node["actor"], hist))
        self.keys = [json.dumps(n, sort_keys=True, separators=(",", ":")) for n in self.nodes]

        self.match = lru_cache(maxsize=32768)(self._match)

    def _match(self, family, depth, actor, history):
        chosen = min((d for f, d in self.tables if f == family), key=lambda d: (abs(d - depth), -d))
        rows = self.tables[family, chosen]
        pos = POSITIONS[family].index
        kinds = tuple(x[1] for x in history)
        sizes = tuple(x[2] for x in history if x[1] == "raise")

        def score(row):
            i, p, h = row
            ks = tuple(x[1] for x in h)
            rs = tuple(x[2] for x in h if x[1] == "raise")
            return (
                abs(len(sizes) - len(rs)),
                edit_distance(kinds, ks),
                abs(pos(p) - pos(actor)),
                sum(abs(pos(x[0]) - pos(y[0])) for x, y in zip(history, h, strict=False))
                + 6 * abs(len(h) - len(history)),
                sum(abs(x - y) for x, y in zip(sizes, rs, strict=False)),
                self.keys[i],
            )

        return min(rows, key=score)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/chiptwister/preflop.npz"))
    args = parser.parse_args()
    import_tables(args.source, args.out)
