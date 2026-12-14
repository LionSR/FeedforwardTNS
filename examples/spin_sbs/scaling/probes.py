"""Validate native samplers on frozen graph-SBS fits; shared by the comparisons."""

import json
import sys
from contextlib import redirect_stdout
from hashlib import sha256

import numpy as np
from flax.serialization import to_bytes

from .csl import L, train, training_samplers, validation_state

CHECKERBOARD = (-1) ** np.indices((L, L)).sum(axis=0).ravel()
FITS = ("exchange", "hamiltonian")
WARMUP_SEED = 100041
SEEDS = range(100042, 100046)


def cross_validate(ham, graph, samplers, probe_stats, *, fits=FITS, seeds=SEEDS):
    """Train each fit once, then probe its frozen variables with every sampler.

    `probe_stats(probe, warmup)` measures one fresh-chain probe and returns
    its row fields. The warm-up seed runs every path at full shape and is
    not reported. Sampler order rotates by one per seed, including skipped
    seeds, so a subset reproduces the rows of the full run. The trained
    variables are checked against their serialized snapshot after each probe.
    """
    seeds = set(seeds)
    if not seeds or not seeds.issubset(SEEDS):
        raise ValueError(f"Select at least one seed from {SEEDS}")
    training = training_samplers(ham, graph)
    for trained in fits:
        state, _ = train(ham, graph, training[trained], use_graph=True)
        snapshot = to_bytes(state.variables)
        digest = sha256(snapshot).hexdigest()[:16]
        order = list(samplers)
        for seed in (WARMUP_SEED, *SEEDS):
            order = order[1:] + order[:1]
            warmup = seed == WARMUP_SEED
            if not warmup and seed not in seeds:
                continue
            for name in order:
                probe = validation_state(state, samplers[name], seed)
                stats = probe_stats(probe, warmup)
                if any(to_bytes(s.variables) != snapshot for s in (probe, state)):
                    raise RuntimeError("Validation changed the trained variables")
                if not warmup:
                    yield dict(
                        train=trained, sampler=name, seed=seed, snapshot=digest, **stats
                    )


def print_jsonl(rows):
    """Stream one compact JSON record per row; NetKet's own output goes to stderr."""
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        for row in rows:
            print(
                json.dumps(row, allow_nan=False, separators=(",", ":")),
                file=output,
                flush=True,
            )
