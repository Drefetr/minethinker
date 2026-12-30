# SPDX-License-Identifier: MIT
"""NumPy feature adapter for the Expert CNNs. The caller supplies cell safety."""

from functools import lru_cache
from pathlib import Path

import numpy as np


Y, X = np.divmod(np.arange(480), 30)
EX, EY = np.minimum(X, 29 - X), np.minimum(Y, 15 - Y)
EDGE, FAR = np.minimum(EX, EY), np.maximum(EX, EY)
CORNER = np.sqrt(EX ** 2 + EY ** 2)
EPS = 1e-5


@lru_cache(maxsize=1)
def _prior_data():
    with np.load(Path(__file__).with_name("wide.npz"), allow_pickle=False) as f:
        weights = dict(f)
    # Only 8 or 16 neighbors contribute per cell. Index 480 denotes off-board.
    grid = np.pad(np.arange(480).reshape(16, 30), 2, constant_values=480)

    def ring(radius):
        return np.stack([
            grid[2 + dy:18 + dy, 2 + dx:32 + dx].ravel()
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if max(abs(dy), abs(dx)) == radius
        ], axis=1)

    return weights, ring(1), ring(2)


def _wide(v, p):
    """Reconstruct the frozen W feature field from six-decimal safety values."""
    hidden = v < 0
    high = p[hidden].max()
    ids = np.flatnonzero(hidden & (p >= high - 0.16))
    if high >= 1 - EPS or len(ids) < 2:
        raise ValueError("Expected an uncertain position with at least two candidates")
    weights, adj, ring = _prior_data()
    near, outer = adj[ids], ring[ids]
    # Off-board values contribute zero to sums and one to products.
    clues = np.append(v, 9)
    prob = np.append(p, 1.0)
    z = 1.0 - prob
    q = z * prob
    entropy = -(prob * np.log(prob.clip(1e-15)) + z * np.log(z.clip(1e-15)))
    zero = prob[adj].prod(1)
    spatial = np.append(zero * hidden, 0.0)[near]
    zero = zero[ids]
    expansion = zero * ((clues[near] < 0).sum(1) + spatial.sum(1))
    spread = q[near].sum(1)
    attention = (q * prob)[near].sum(1)
    variance = q[outer].sum(1)

    def neighborhood(g):
        digits = clues[g]
        visible, covered = (digits >= 0) & (digits < 9), digits < 0
        n = visible.sum(1)
        # A visible neighbor has probability 1 and zero risk and variance.
        mass = np.where(covered, prob[g], 0.0)
        var = q[g]
        return [
            covered.sum(1), n, mass.sum(1), entropy[g].sum(1), var.sum(1),
            z[g].sum(1), mass.max(1), prob[g].min(1), (var * var).sum(1),
            (mass * mass).sum(1), (mass > 0.8).sum(1), (var > 0.14).sum(1),
            (prob[g] < 0.05).sum(1), var.max(1),
            np.where(visible, digits, 0).sum(1) / n.clip(1),
            np.where(visible, digits, 9).min(1),
        ]

    features = np.column_stack([
        np.full(len(ids), (hidden.sum() - 99) / 381), p[ids], EDGE[ids], EDGE[ids] == 0,
        FAR[ids], CORNER[ids] == 0, CORNER[ids], zero, expansion, spread, attention,
        np.sqrt(q)[near].sum(1), spatial.max(1), spatial.sum(1), zero * variance, variance,
        *neighborhood(near), *neighborhood(outer),
    ])
    x = np.clip((features - weights["mu"]) / weights["sd"], -10.0, 10.0)
    h = np.tanh(x @ weights["AdjustedNet_w"] + weights["AdjustedNet_b"])
    raw = (h * weights["AdjustedNet_v"]).sum(2).mean(0) - 0.60 * (high - p[ids])

    # Keep W's small tie bonus and centering constant. Order is row-major.
    top = np.flatnonzero(p[ids] >= high - EPS)
    signal = zero[top] if zero[top].max() > 0.05 else spread[top]
    raw[top[np.argmax(signal >= signal.max() - EPS)]] += 0.01
    best = raw[p[ids] >= high - 0.04].max()
    field = np.full(480, -1.0, dtype=np.float32)
    field[ids] = np.clip((raw - best) * 8, -0.95, 0.95)
    return field


def _neighbors(values):
    cells = values.reshape(16, 30)
    padded = np.pad(cells, 1)
    total = np.zeros_like(cells)
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                total += padded[dy:dy + 16, dx:dx + 30]
    return total.ravel()


def _array(name, value):
    a = np.asarray(value)
    if a.shape != (16, 30) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite numeric array of shape (16, 30)")
    return a.ravel()


def encode(view, safety, wide=None):
    """Encode one 16 x 30 observation into [1, 32, 16, 30] float32.

    view has integer clues 0..8 and -1 for covered cells. safety is the caller's
    per-cell probability of being safe, including 1 for visible cells. Optional
    wide supplies the W plane directly, with -1 outside the candidate set.
    """
    v = _array("view", view)
    if np.any((v < -1) | (v > 8) | (v != np.floor(v))):
        raise ValueError("view must contain -1 or an integer clue from 0 through 8")
    v = v.astype(np.int8)
    hidden = v < 0
    if not 99 < hidden.sum() <= 477:
        raise ValueError("Expected a nonterminal Expert position with at least three clues")
    p = _array("safety", safety).astype(np.float64)
    if np.any((p < 0) | (p > 1)) or np.any(p[~hidden] != 1):
        raise ValueError("safety must be in [0, 1] and equal 1 on visible cells")
    p = np.round(p, 6)
    if abs((1 - p).sum() - 99) > 0.0005:
        raise ValueError("Expected safety estimates consistent with 99 mines")
    if wide is None:
        w = _wide(v, p)
    else:
        w = _array("wide", wide).astype(np.float64)
        if np.any((w != -1) & (abs(w) > 0.950001)) or np.any(w[~hidden] != -1):
            raise ValueError("wide must use -1 for excluded cells and [-0.95, 0.95] elsewhere")
        if (w > -0.99).sum() < 2:
            raise ValueError("Expected at least two eligible cells")
        w = w.astype(np.float32)
    p = p.astype(np.float32)
    mine = p <= EPS
    unknown = hidden & ~mine & ~(p >= 1 - EPS)
    best = p[hidden].max()
    gap = best - p
    known = _neighbors(mine.astype(np.float32))
    count = _neighbors(unknown.astype(np.float32))
    clue = np.maximum(v, 0)
    deficit = (clue - known) * ~hidden
    risk = 1.0 - p
    var = p * risk
    planes = [
        *(v == d for d in range(9)), hidden, mine, unknown, clue / 5.0, deficit / 4.0,
        deficit / np.maximum(count, 1.0), known / 4.0, count / 8.0, risk, var * 4,
        np.exp(_neighbors(np.log(np.maximum(p, 1e-8)))), _neighbors(var) / 1.5,
        _neighbors(risk) / 4.0, (gap <= EPS) & hidden, w > -0.99,
        np.clip(gap * 8, -1, 1) * hidden, w, (hidden.sum() - 99) / 381, best,
        EDGE == 0, EDGE / 7.0, CORNER / 16.0, np.ones_like(EDGE),
    ]
    x = np.stack([np.broadcast_to(a, (480,)) for a in planes]).astype(np.float32)
    return x.reshape(1, 32, 16, 30).astype(np.float16).astype(np.float32)
