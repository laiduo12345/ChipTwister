"""Pinned NumPy inference: no sampling, EV estimation or online search."""

import time
from pathlib import Path

import numpy as np

from .artifacts import verify
from .contracts import ABSTRACT_ACTIONS, PolicyCandidate, PolicyRequest, PolicyResponse
from .encoding import encode, project_actions
from .upstream.deep_cfr_lookup import DeepCFRLookup


class FullhouseRuntime:
    def __init__(self, directory: Path):
        verify(directory)
        self.lookup = DeepCFRLookup(
            directory / "deep_cfr_model.npz", directory / "preflop_equity.npz"
        )
        # Load the evaluator before accepting the first timed request.
        from .upstream.features import _evaluate_hand_strength

        _evaluate_hand_strength(12, 24, [0, 14, 28])

    def policy(self, request: PolicyRequest) -> PolicyResponse:
        started = time.monotonic()
        actions = project_actions(request.state)
        mask = np.asarray([a is not None for a in actions], dtype=np.float32)
        features = encode(request.state, self.lookup._equity_tables, mask)
        probabilities = self.lookup._model_strategy(features, mask, self.lookup._models[0])
        merged: dict[tuple[str, str | None], PolicyCandidate] = {}
        for i, action in enumerate(actions):
            if action is None:
                continue
            key = (action.type, getattr(action, "to", None))
            if key in merged:
                merged[key].probability += float(probabilities[i])
                merged[key].abstractActions.append(ABSTRACT_ACTIONS[i])
            else:
                merged[key] = PolicyCandidate(
                    action=action,
                    probability=float(probabilities[i]),
                    abstractActions=[ABSTRACT_ACTIONS[i]],
                )
        # Normalize float32 rounding once before crossing the JSON boundary.
        total = sum(c.probability for c in merged.values())
        for candidate in merged.values():
            candidate.probability /= total
        return PolicyResponse(
            requestId=request.requestId,
            mappedNineMax=len(request.state.players) > 6,
            activePlayers=sum(not p.folded for p in request.state.players),
            elapsedMs=(time.monotonic() - started) * 1000,
            candidates=list(merged.values()),
        )
