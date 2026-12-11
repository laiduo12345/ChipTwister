# Fullhouse runtime

Source: https://github.com/advitrocks9/fullhouse-bot/tree/e504793d480b1b975f25258d25939b45c6dbd5a4

`features.py` and `deep_cfr_lookup.py` originate in upstream `bot/`. The only lookup change is an explicit optional equity table path. WebPoker adaptation lives outside this directory. Preserve upstream copyright and LICENSE. No vendored game engine or training code is included.

Weights are fetched separately by `python -m pokermodel.fullhouse.artifacts`; they are not committed to this repository.
