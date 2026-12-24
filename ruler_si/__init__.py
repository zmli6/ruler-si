"""Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement."""
from .budget import Account
from .constants import EPSILON, K_SIGMA, N_SIGMA_TASKS, TAU
from .gate import GateModel
from .noise import OnlineSigma, pooled_sd, min_detectable_gain
from .rule import Comparison, Decision, native_accept, replay
from .selection import Selector, lcb

__all__ = ['Account', 'Comparison', 'Decision', 'GateModel', 'OnlineSigma', 'Selector', 'EPSILON', 'K_SIGMA', 'N_SIGMA_TASKS',
           'TAU', 'lcb', 'native_accept', 'pooled_sd', 'min_detectable_gain', 'replay']
__version__ = '0.1.0'
