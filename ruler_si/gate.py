"""The learned stop gate: predicts whether continuing a comparison to its cap would change the decision.

At every look before the cap the gate scores 15 features of the evidence so far; the comparison stops when the predicted
probability of a changed decision ``1 - p_agree`` is at most ``tau``. The deployed model (``assets/gate.json``) is an
L1-regularised logistic regression on standardised features.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib import resources
from typing import Optional, Sequence

import numpy as np

FEATURES = ('z', 'abs_z', 'to_upper', 'above_futility', 'above_harm', 'frac_seen', 'log_left', 'log_seen', 'disagree_rate',
            'sign_z', 'abs_sign_z', 'margin', 'prov_accept', 'z_x_prov', 'h0_ref')
HARM_LINE = 3.0
MARGIN_MAX = 10.0


@dataclass
class GateModel:
    mu: np.ndarray
    sd: np.ndarray
    intercept: float
    coef: np.ndarray
    tau: Optional[float] = None

    @classmethod
    def from_dict(cls, d) -> 'GateModel':
        if tuple(d['features']) != FEATURES:
            raise ValueError('unexpected feature order')
        return cls(np.array(d['mu'], float), np.array(d['sd'], float), float(d['intercept']), np.array(d['coef'], float),
                   d.get('tau'))

    @classmethod
    def default(cls) -> 'GateModel':
        with resources.files(__package__).joinpath('assets/gate.json').open() as f:
            return cls.from_dict(json.load(f))

    def p_agree(self, F: np.ndarray) -> np.ndarray:
        """Probability that the decision on the tasks so far equals the decision at the cap. ``F``: (..., 15) float32."""
        x = self.intercept + ((F - self.mu) / self.sd) @ self.coef
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def p_change(self, F: np.ndarray) -> np.ndarray:
        return np.asarray(1.0 - self.p_agree(F), np.float64)


def look_features(G, D, var, looks, lines, cap: int, alt, c_beta: float, h0_ref: bool) -> np.ndarray:
    """Gate features at each look.

    G, D, var, alt: (..., K) arrays at the looks: sum of paired differences, sum of their absolute values, variance of the
    sum (``V_j``), and the cumulative minimum detectable gain ``j * delta``. Returns float32 features (..., K, 15).
    """
    nk = np.asarray(looks, float)
    v = np.asarray(var, float)
    sd = np.sqrt(np.where(v > 0, v, 1.0))
    z = np.where(v > 0, G / sd, 0.0)
    fut = 1.0 * alt / sd - c_beta
    s2 = np.maximum(np.where(nk > 1, (D - G ** 2 / nk) / np.maximum(nk - 1, 1), 0.0), 1.0 / nk)
    rem = cap - nk
    margin = np.minimum(np.abs(G) * math.sqrt(cap) / np.sqrt(nk * np.maximum(rem, 1e-9) * s2), MARGIN_MAX)
    prov = (G > 0).astype(float)
    sz = G / np.sqrt(np.maximum(D, 1.0))
    shape = np.broadcast_shapes(np.shape(z), np.shape(nk))
    full = lambda a: np.broadcast_to(a, shape)  # noqa: E731
    cols = [z, np.abs(z), np.asarray(lines)[..., :] - z, z - fut, z + HARM_LINE, full(nk / cap), full(np.log1p(rem)),
            full(np.log(nk)), D / nk, sz, np.abs(sz), margin, prov, z * (2 * prov - 1), np.full(shape, float(bool(h0_ref)))]
    return np.stack([full(c) for c in cols], -1).astype(np.float32)


def mean_p_change(models: Sequence[GateModel], F: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 - np.mean([m.p_agree(F) for m in models], 0), np.float64)
