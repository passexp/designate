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

#: Integrate each arm over the logit interval where its posterior density is
#: within ``exp(-_WINDOW_LOG_DROP)`` of its peak.
_WINDOW_LOG_DROP = 60.0
#: Absolute and relative tolerance of the quadrature.
_ATOL = 1e-15
_RTOL = 1e-12
#: Fewest starting intervals per arm, and per posterior standard deviation.
_MIN_INTERVALS = 64
_INTERVALS_PER_SD = 4
#: Most intervals per arm before the quadrature is declared not to converge.
_MAX_INTERVALS = 2**20
#: How far the probabilities may sum from 1 before the computation is rejected.
_SUM_TOLERANCE = 1e-9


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
    decaying tails (for any positive shape parameters), so the trapezoid
    rule converges geometrically.  Each integral is taken over the interval
    where ``f_k`` is within ``exp(-60)`` of its peak, starting from a step of
    a quarter of the posterior's standard deviation on the logit scale, and
    the number of intervals is doubled until two successive doublings each
    change the estimate by at most an absolute 1e-15 or relative 1e-12.  The
    CDFs are evaluated with both ``θ`` and ``1 - θ`` computed from ``y``
    directly, so no precision is lost near 0 or 1.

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

    probs = np.array([_argmax_prob(k, a, b) for k in range(a.size)])
    total = float(probs.sum())
    if abs(total - 1.0) > _SUM_TOLERANCE:
        msg = f"Thompson sampling probabilities sum to {total!r}, not 1"
        raise RuntimeError(msg)
    return [float(p) for p in probs / total]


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
    that underflows (``|y|`` beyond about 745, reached only when a shape
    parameter is small) it falls back to the closed-form log density.
    """
    lower = y <= 0
    small = np.where(lower, expit(y), expit(-y))  # min(θ, 1 - θ)
    jacobian = expit(y) * expit(-y)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(lower, beta_dist.pdf(small, a, b), beta_dist.pdf(small, b, a)) * jacobian
    bad = ~np.isfinite(out) | (small == 0)
    out[bad] = np.exp(_log_density(y[bad], a, b))
    return out


def _cdf(y: np.ndarray, a: float, b: float) -> np.ndarray:
    """``P(logit(θ) <= y)`` for ``θ ~ Beta(a, b)``, accurate in both tails."""
    lower = y <= 0
    out = np.empty_like(y)
    out[lower] = betainc(a, b, expit(y[lower]))
    # I_x(a, b) = 1 - I_{1-x}(b, a), with 1 - x = expit(-y) computed exactly.
    out[~lower] = betaincc(b, a, expit(-y[~lower]))
    return out


def _window(a: float, b: float) -> tuple[float, float]:
    """Logit interval where the density of ``Beta(a, b)`` is within ``exp(-60)`` of its peak."""
    mode = float(np.log(a / b))  # the logit density is maximized at log(a / b)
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


def _argmax_prob(k: int, a: np.ndarray, b: np.ndarray) -> float:
    """``P(θ_k > θ_j for all j ≠ k)`` by geometrically convergent trapezoid quadrature."""
    others = [j for j in range(a.size) if j != k]
    lo, hi = _window(a[k], b[k])

    def integrand(y: np.ndarray) -> np.ndarray:
        value = _density(y, a[k], b[k])
        for j in others:
            value *= _cdf(y, a[j], b[j])
        return value

    # The logit density's curvature at its mode is -ab/(a+b): start with a step
    # that resolves the peak, so successive estimates cannot agree by missing it.
    sd = float(np.sqrt((a[k] + b[k]) / (a[k] * b[k])))
    n = max(_MIN_INTERVALS, int(np.ceil(_INTERVALS_PER_SD * (hi - lo) / sd)))
    values = integrand(np.linspace(lo, hi, n + 1))
    estimate = _trapezoid(values, (hi - lo) / n)
    agreed = False
    while n < _MAX_INTERVALS:
        n *= 2
        midpoints = integrand(lo + (hi - lo) * (np.arange(1, n, 2) / n))
        merged = np.empty(n + 1)
        merged[0::2], merged[1::2] = values, midpoints
        values = merged
        refined = _trapezoid(values, (hi - lo) / n)
        close = abs(refined - estimate) <= max(_ATOL, _RTOL * abs(refined))
        if close and agreed:  # two successive doublings agree
            return refined
        agreed, estimate = close, refined
    msg = f"Thompson sampling quadrature did not converge for arm {k} (alpha={a}, beta={b})"
    raise RuntimeError(msg)


def _trapezoid(values: np.ndarray, h: float) -> float:
    return float(h * (values.sum() - 0.5 * (values[0] + values[-1])))
