"""Thompson Sampling with Beta posteriors per arm.

Binary outcomes update the Beta posterior directly; bounded continuous
outcomes are rescaled to ``[0, 1]`` and used as fractional successes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from scipy.special import betainc, betaincc, betaln, expit, log_expit
from scipy.stats import beta as beta_dist

from designate.types import Covariates, Observation

from ._util import rescale
from .base import IncrementalModel, ModelParams

#: Each arm's density is treated as zero outside the logit interval where it is
#: within ``exp(-_WINDOW_LOG_DROP)`` of its peak, and its CDF as 1 above it.
_WINDOW_LOG_DROP = 700.0
#: Starting panels within ``_CORE_SCALES`` local scales of an arm's mode are at
#: most ``_PANEL_SCALES`` local scales wide (see :class:`_Arm`).
_CORE_SCALES = 12.0
_PANEL_SCALES = 2.0
#: Gauss–Legendre orders compared on each panel.
_LOW_ORDER, _HIGH_ORDER = 16, 32
#: A panel is accepted when the two orders agree to this relative tolerance, or
#: to ``_ATOL_SHARE`` of the arm's first total estimate divided among the panels.
_RTOL = 1e-12
_ATOL_SHARE = 1e-13
#: Most panels before the quadrature is declared not to converge.
_MAX_PANELS = 200_000
#: How far the probabilities may sum from 1 before the computation is rejected.
_SUM_TOLERANCE = 1e-9

_GL_LOW = np.polynomial.legendre.leggauss(_LOW_ORDER)
_GL_HIGH = np.polynomial.legendre.leggauss(_HIGH_ORDER)


class ThompsonSamplingParams(ModelParams):
    """Hyperparameters for :class:`ThompsonSamplingModel`."""

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    outcome_min: float = 0.0
    outcome_max: float = 1.0


class ThompsonSamplingModel(IncrementalModel):
    """Independent Beta(alpha, beta) posterior per treatment arm.

    Assignment probabilities are the exact probability that each arm has the
    largest posterior draw, computed by deterministic quadrature
    (:func:`beta_argmax_probs`).  They depend only on the posteriors, so they
    are computed once per posterior state and use no randomness.
    """

    Params = ThompsonSamplingParams

    @property
    def params(self) -> ThompsonSamplingParams:
        return cast(ThompsonSamplingParams, self._params)

    def _reset(self) -> None:
        self.alphas = {t: self.params.prior_alpha for t in self.treatment_labels}
        self.betas = {t: self.params.prior_beta for t in self.treatment_labels}
        self._probs_cache: tuple[tuple[float, ...], dict[str, float]] | None = None

    def _update(self, observation: Observation) -> None:
        t = self.treatment_labels[self._label_index(observation.treatment)]
        assert observation.response is not None
        r = rescale(observation.response, self.params.outcome_min, self.params.outcome_max)
        self.alphas[t] += r
        self.betas[t] += 1.0 - r

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        labels = self.treatment_labels
        key = tuple(self.alphas[t] for t in labels) + tuple(self.betas[t] for t in labels)
        if self._probs_cache is None or self._probs_cache[0] != key:
            probs = beta_argmax_probs(
                [self.alphas[t] for t in labels], [self.betas[t] for t in labels]
            )
            self._probs_cache = (key, dict(zip(labels, probs, strict=True)))
        return dict(self._probs_cache[1])

    def _get_state(self) -> dict[str, Any]:
        return {"alphas": dict(self.alphas), "betas": dict(self.betas)}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.alphas = dict(state["alphas"])
        self.betas = dict(state["betas"])
        self._probs_cache = None


# ── P(argmax) over independent Beta posteriors ───────────────────────


def beta_argmax_probs(alphas: Sequence[float], betas: Sequence[float]) -> list[float]:
    """Probability that each of independent ``Beta(alphas[k], betas[k])`` draws is the largest.

    Arm *k*'s probability is the one-dimensional integral
    ``∫ f_k(y) ∏_{j≠k} F_j(y) dy`` over the logit scale ``y = log(θ / (1 - θ))``,
    where ``f_k`` is arm *k*'s density and ``F_j`` arm *j*'s CDF.  On that
    scale every Beta density is smooth and log-concave with exponentially
    decaying tails, for any positive shape parameters.

    Each arm's density is truncated to the interval where it is within
    ``exp(-700)`` of its peak (near the bottom of double precision), and its
    CDF is taken as 1 above that interval but never as 0 below it, so even a
    dominated arm's tiny probability keeps its relative accuracy.  The union
    of those intervals is cut into panels; within 12 local scales of any
    arm's mode no panel is wider than two local scales of that arm, which
    resolves a narrow arm's step-like CDF inside a wide arm's integral.  Every panel is
    integrated with 16- and 32-point Gauss–Legendre rules, which converge
    geometrically on smooth, resolved integrands; a panel whose two rules
    differ by more than 1e-12 relative (or its share of 1e-13 of the arm's
    total) is bisected until they agree.  CDFs use the regularized
    incomplete beta function with ``θ`` and ``1 - θ`` both computed from
    ``y``, so no precision is lost near 0 or 1.

    The result is deterministic.  It is checked against the identity that
    the probabilities sum to 1, then normalized.

    Raises:
        ValueError: If the inputs are not positive and finite or differ in length.
        RuntimeError: If the quadrature does not converge or fails the sum check.
    """
    a = np.asarray(alphas, dtype=float)
    b = np.asarray(betas, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        msg = "alphas and betas must be non-empty sequences of the same length"
        raise ValueError(msg)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(a > 0) and np.all(b > 0)):
        msg = f"Beta parameters must be positive and finite, got alphas={a}, betas={b}"
        raise ValueError(msg)
    if a.size == 1:
        return [1.0]

    arms = [_Arm(float(ak), float(bk)) for ak, bk in zip(a, b, strict=True)]
    probs = _integrate(arms, _initial_panels(arms))
    total = float(probs.sum())
    if abs(total - 1.0) > _SUM_TOLERANCE:
        msg = f"Thompson sampling probabilities sum to {total!r}, not 1 (alpha={a}, beta={b})"
        raise RuntimeError(msg)
    return [float(p) for p in probs / total]


class _Arm:
    """One Beta posterior on the logit scale: its window, mode and local scale."""

    def __init__(self, a: float, b: float) -> None:
        self.a, self.b = a, b
        self.mode = float(np.log(a / b))  # the logit density is maximized at log(a / b)
        self.lo, self.hi = _window(a, b, self.mode)
        # The log density's curvature at the mode is -ab/(a+b), so a large
        # posterior is a Gaussian of this width.  A small one is not Gaussian, so
        # the scale is capped at 1; adaptive bisection resolves the rest.
        self.scale = min(float(np.sqrt((a + b) / (a * b))), 1.0)

    def density(self, y: np.ndarray) -> np.ndarray:
        out = np.zeros_like(y)
        inside = (y >= self.lo) & (y <= self.hi)
        out[inside] = _density(y[inside], self.a, self.b)
        return out

    def cdf(self, y: np.ndarray) -> np.ndarray:
        # Only the upper tail is truncated: a tiny CDF below the window still
        # sets the relative size of a dominated arm's probability.
        out = np.ones_like(y)
        below = y <= self.hi
        out[below] = _cdf(y[below], self.a, self.b)
        return out


def _initial_panels(arms: list[_Arm]) -> np.ndarray:
    """Panels ``(lo, hi)`` covering every window.

    Inside an arm's core (``_CORE_SCALES`` local scales around its mode),
    panels are at most ``_PANEL_SCALES`` local scales of the narrowest arm
    whose core covers them, so every sharp feature (a density peak, a narrow
    arm's step-like CDF) is resolved from the start.  The smooth tails start
    as single panels and are bisected adaptively.
    """
    edges = np.unique(
        [
            e
            for arm in arms
            for e in (
                arm.lo,
                arm.hi,
                arm.mode,
                max(arm.lo, arm.mode - _CORE_SCALES * arm.scale),
                min(arm.hi, arm.mode + _CORE_SCALES * arm.scale),
            )
        ]
    )
    panels = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mid = 0.5 * (lo + hi)
        if not any(arm.lo <= mid <= arm.hi for arm in arms):
            continue  # no density here
        cores = [arm.scale for arm in arms if abs(mid - arm.mode) <= _CORE_SCALES * arm.scale]
        n = int(np.ceil((hi - lo) / (_PANEL_SCALES * min(cores)))) if cores else 1
        cuts = np.linspace(lo, hi, n + 1)
        panels.extend(zip(cuts[:-1], cuts[1:], strict=True))
    return np.array(panels)


def _integrate(arms: list[_Arm], panels: np.ndarray) -> np.ndarray:
    """Adaptive composite Gauss–Legendre integral of every arm's argmax integrand."""
    totals = np.zeros(len(arms))
    floor: np.ndarray | None = None
    n_panels = len(panels)
    while len(panels):
        if n_panels > _MAX_PANELS:
            msg = "Thompson sampling quadrature did not converge"
            raise RuntimeError(msg)
        low = _panel_integrals(arms, panels, _GL_LOW)
        high = _panel_integrals(arms, panels, _GL_HIGH)
        if floor is None:
            floor = _ATOL_SHARE * np.abs(high.sum(axis=0)) / len(panels)
        ok = np.all(np.abs(high - low) <= np.maximum(_RTOL * np.abs(high), floor), axis=1)
        totals += high[ok].sum(axis=0)
        bad = panels[~ok]
        mid = 0.5 * (bad[:, 0] + bad[:, 1])
        panels = np.concatenate(
            [np.column_stack([bad[:, 0], mid]), np.column_stack([mid, bad[:, 1]])]
        )
        n_panels += len(bad)
    return totals


def _panel_integrals(
    arms: list[_Arm], panels: np.ndarray, rule: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """``(n_panels, n_arms)`` integrals of ``f_k ∏_{j≠k} F_j`` over each panel."""
    nodes, weights = rule
    half = 0.5 * (panels[:, 1] - panels[:, 0])
    y = (0.5 * (panels[:, 0] + panels[:, 1]))[:, None] + half[:, None] * nodes[None, :]
    cdfs = np.stack([arm.cdf(y) for arm in arms])
    # Leave-one-out products of the CDFs, without dividing by values that may be 0.
    before = np.cumprod(np.concatenate([np.ones_like(cdfs[:1]), cdfs[:-1]]), axis=0)
    after = np.cumprod(np.concatenate([np.ones_like(cdfs[:1]), cdfs[:0:-1]]), axis=0)[::-1]
    others = before * after
    integrand = np.stack([arm.density(y) for arm in arms]) * others
    return ((integrand @ weights) * half).T


def _log_density(y: np.ndarray | float, a: float, b: float) -> np.ndarray:
    """Log density of ``logit(θ)`` for ``θ ~ Beta(a, b)``.

    Loses about ``(a + b)`` ulps to cancellation, which is harmless for
    locating the integration window; :func:`_density` is accurate.
    """
    y = np.asarray(y, dtype=float)
    return a * log_expit(y) + b * log_expit(-y) - betaln(a, b)


def _density(y: np.ndarray, a: float, b: float) -> np.ndarray:
    """Density of ``logit(θ)`` for ``θ ~ Beta(a, b)``: ``pdf(θ) · θ · (1 - θ)``.

    Uses scipy's Beta pdf (accurate for large parameters) on whichever of
    ``θ``, ``1 - θ`` is smaller, both computed from ``y`` directly.  Where
    that is below 1e-300 (``|y| > 690``; scipy's pdf fails on subnormal
    inputs) it uses the closed-form log density, whose cancellation error
    only matters for large parameters, whose density is negligible there.
    """
    lower = y <= 0
    small = np.where(lower, expit(y), expit(-y))  # min(θ, 1 - θ), exactly
    out = np.empty_like(y)
    normal = small >= 1e-300
    for mask, (p, q) in ((normal & lower, (a, b)), (normal & ~lower, (b, a))):
        out[mask] = beta_dist.pdf(small[mask], p, q) * expit(y[mask]) * expit(-y[mask])
    out[~normal] = np.exp(_log_density(y[~normal], a, b))
    return out


def _cdf(y: np.ndarray, a: float, b: float) -> np.ndarray:
    """``P(logit(θ) <= y)`` for ``θ ~ Beta(a, b)``, accurate in both tails."""
    lower = y <= 0
    out = np.empty_like(y)
    out[lower] = betainc(a, b, expit(y[lower]))
    # I_x(a, b) = 1 - I_{1-x}(b, a), with 1 - x = expit(-y) computed exactly.
    out[~lower] = betaincc(b, a, expit(-y[~lower]))
    return out


def _window(a: float, b: float, mode: float) -> tuple[float, float]:
    """Logit interval where the density is within ``exp(-_WINDOW_LOG_DROP)`` of its peak."""
    cutoff = float(_log_density(mode, a, b)) - _WINDOW_LOG_DROP

    def edge(direction: float) -> float:
        inner, step = mode, 1.0
        outer = mode + direction * step
        while _log_density(outer, a, b) > cutoff:  # log-concave: bracket by doubling
            inner, step = outer, 2 * step
            outer = mode + direction * step
        for _ in range(200):  # then bisect
            mid = 0.5 * (inner + outer)
            if mid in (inner, outer):
                break
            if _log_density(mid, a, b) > cutoff:
                inner = mid
            else:
                outer = mid
        return outer

    return edge(-1.0), edge(1.0)
