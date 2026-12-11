"""Fullhouse policy adapter for simulator hands."""

import numpy as np

from pokermodel.fullhouse.encoding import encode, project_actions
from pokermodel.fullhouse.public_state import from_request
from pokermodel.fullhouse.runtime import FullhouseRuntime
from pokermodel.shared.game import menu


class Frozen:
    def __init__(self, artifacts):
        self.lookup = FullhouseRuntime(artifacts).lookup
        self.cache = {}

    def policy(self, h):
        s = from_request(h.request())
        projected = project_actions(s)
        m = menu(h)
        for i, a in enumerate(projected):
            if (a is None) != (m[i] < 0):
                raise AssertionError("Fullhouse/ChipTwister mask mismatch")
            if a is not None and a.type in ("bet", "raise") and int(a.to) != m[i]:
                raise AssertionError("Fullhouse/ChipTwister sizing mismatch")
        mask = np.array([a is not None for a in projected], np.float32)
        x = encode(s, self.lookup._equity_tables, mask)
        key = x.tobytes()
        p = self.cache.get(key)
        if p is None:
            p = self.lookup._model_strategy(x, mask, self.lookup._models[0])
            if len(self.cache) >= 32768:
                self.cache.clear()
            self.cache[key] = p
        return p
