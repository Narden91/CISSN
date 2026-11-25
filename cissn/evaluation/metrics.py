"""
Evaluation metrics for time-series forecasting and uncertainty quantification.

Covers: point metrics (MSE, MAE, RMSE, MAPE), interval metrics (PICP, MPIW),
scoring rules (Winkler, CRPS), and calibration diagnostics.
"""
import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim >= 1 and y_true.shape == y_pred.shape and y_true.size > 32_000_000:
        row_size = max(1, y_true.size // y_true.shape[0])
        step = max(1, 16_000_000 // row_size)
        total = 0.0
        for start in range(0, y_true.shape[0], step):
            diff = y_true[start:start + step] - y_pred[start:start + step]
            total += float(np.sum(diff * diff, dtype=np.float64))
        return total / y_true.size
    return float(np.mean((y_true - y_pred) ** 2))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim >= 1 and y_true.shape == y_pred.shape and y_true.size > 32_000_000:
        row_size = max(1, y_true.size // y_true.shape[0])
        step = max(1, 16_000_000 // row_size)
        total = 0.0
        for start in range(0, y_true.shape[0], step):
            diff = np.abs(y_true[start:start + step] - y_pred[start:start + step])
            total += float(np.sum(diff, dtype=np.float64))
        return total / y_true.size
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-8)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def compute_picp(lower: np.ndarray, upper: np.ndarray, y_true: np.ndarray) -> float:
    """
    Prediction Interval Coverage Probability (PICP):
    fraction of true values falling within the prediction interval.
    """
    covered = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(covered))


def compute_joint_picp(lower: np.ndarray, upper: np.ndarray, y_true: np.ndarray) -> float:
    """
    Joint Prediction Interval Coverage Probability:
    fraction of samples where ALL horizon and feature elements are simultaneously covered.
    """
    covered = (y_true >= lower) & (y_true <= upper)
    if covered.ndim > 1:
        axes = tuple(range(1, covered.ndim))
        covered_joint = np.all(covered, axis=axes)
    else:
        covered_joint = covered
    return float(np.mean(covered_joint))


def compute_mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """
    Mean Prediction Interval Width (MPIW):
    average width of the prediction interval.
    """
    return float(np.mean(upper - lower))


def winkler_score(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """
    Winkler (interval) score: penalizes wide intervals and rewards coverage.

    Score = width + (2/alpha) * max(lower - y_true, 0) + (2/alpha) * max(y_true - upper, 0)

    Lower is better.
    """
    width = upper - lower
    penalty_low = (2.0 / alpha) * np.maximum(lower - y_true, 0)
    penalty_high = (2.0 / alpha) * np.maximum(y_true - upper, 0)
    return float(np.mean(width + penalty_low + penalty_high))


def per_origin_interval_scores(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
) -> np.ndarray:
    """Return coverage, width, and Winkler score for each forecast origin.

    Rows preserve chronological origin order. This is the atomic evidence used
    by paired moving-block inference; aggregate metrics alone lose that pairing.
    """
    if lower.shape != upper.shape or lower.shape != y_true.shape:
        raise ValueError("lower, upper, and y_true must have the same shape.")
    if lower.ndim < 1:
        raise ValueError("interval arrays must have an origin axis.")
    axes = tuple(range(1, lower.ndim))
    inv_alpha2 = 2.0 / alpha
    if not axes:
        covered = (y_true >= lower) & (y_true <= upper)
        width = upper - lower
        element_score = (
            width
            + inv_alpha2 * np.maximum(lower - y_true, 0)
            + inv_alpha2 * np.maximum(y_true - upper, 0)
        )
        return np.column_stack((covered.astype(float), width, element_score))
    n_origins = lower.shape[0]
    if n_origins > 128:
        out = np.empty((n_origins, 3), dtype=np.float64)
        for start in range(0, n_origins, 128):
            stop = min(start + 128, n_origins)
            lo = lower[start:stop]
            hi = upper[start:stop]
            t = y_true[start:stop]
            covered = (t >= lo) & (t <= hi)
            width = hi - lo
            element_score = width + inv_alpha2 * (np.maximum(lo - t, 0) + np.maximum(t - hi, 0))
            out[start:stop, 0] = covered.mean(axis=axes)
            out[start:stop, 1] = width.mean(axis=axes)
            out[start:stop, 2] = element_score.mean(axis=axes)
        return out
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower
    element_score = (
        width
        + inv_alpha2 * np.maximum(lower - y_true, 0)
        + inv_alpha2 * np.maximum(y_true - upper, 0)
    )
    return np.column_stack((
        covered.mean(axis=axes),
        width.mean(axis=axes),
        element_score.mean(axis=axes),
    ))


def crps_gaussian(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
) -> float:
    """
    Continuous Ranked Probability Score (CRPS) for Gaussian predictive distributions.

    CRPS = σ * [ν * (2·Φ(ν) − 1) + 2·φ(ν) − 1/√π]

    where ν = (y_true − μ) / σ, and φ, Φ are the standard normal PDF and CDF.

    Args:
        y_true: Ground truth values.
        y_pred: Mean predictions (μ).
        y_std: Standard deviation estimates (σ).

    Returns:
        Mean CRPS across all samples.
    """
    from scipy.stats import norm

    y_std = np.maximum(y_std, 1e-8)
    nu = (y_true - y_pred) / y_std
    phi = norm.pdf(nu)
    Phi = norm.cdf(nu)
    crps = y_std * (nu * (2 * Phi - 1) + 2 * phi - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def fit_coverage_bin_edges(reference_scores: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Fit prespecified bin edges from a 1-D difficulty score on reference data.

    Conditional-coverage claims require comparing methods on the SAME bins,
    not on each method's own state partition -- otherwise a coverage-by-group
    table is not a fair comparison. This bins a single scalar score (e.g. the
    fitted state-scaled sigma(s), or ||state||) into n_bins equal-frequency
    groups using quantiles of reference_scores (fit on train or calibration
    data), returning n_bins - 1 interior edges usable by
    ``np.digitize`` on any later data, including test.
    """
    reference_scores = np.asarray(reference_scores).reshape(-1)
    if reference_scores.size == 0:
        raise ValueError("reference_scores must contain at least one sample.")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be a positive integer; got {n_bins}.")
    quantile_levels = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(reference_scores, quantile_levels)
    return np.unique(edges)


def conditional_coverage_by_bin(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    bin_edges: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Per-bin marginal coverage and prespecified-bin summaries.

    Splits samples into groups by ``np.digitize(scores, bin_edges)`` -- the
    SAME edges (from ``fit_coverage_bin_edges``) must be reused across every
    method being compared, so coverage-by-group is a fair, method-agnostic
    comparison rather than each method scored against its own partition.

    Returns a dict with per-bin sample count and coverage, plus
    ``worst_prespecified_bin_coverage`` is the minimum coverage among the
    supplied bins. It is a descriptive diagnostic, not a worst-slab guarantee.
    ``worst_slab_coverage`` remains as a compatibility alias for old readers.
    """
    scores = np.asarray(scores).reshape(-1)
    covered = (y_true >= lower) & (y_true <= upper)
    if covered.ndim > 1:
        # Per-sample marginal coverage fraction over the horizon-feature
        # block; per-bin coverage below averages that over samples in the bin.
        covered = covered.reshape(covered.shape[0], -1).mean(axis=1)
    bin_ids = np.digitize(scores, bin_edges)
    nominal = 1.0 - alpha

    bins = {}
    coverages = []
    for b in range(len(bin_edges) + 1):
        mask = bin_ids == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        cov_b = float(covered[mask].mean())
        bins[int(b)] = {"n_samples": n_b, "coverage": cov_b}
        coverages.append(cov_b)

    if not coverages:
        return {
            "bins": {},
            "worst_prespecified_bin_coverage": None,
            "worst_slab_coverage": None,
            "max_coverage_deviation": None,
        }

    worst_coverage = float(min(coverages))
    return {
        "bins": bins,
        "worst_prespecified_bin_coverage": worst_coverage,
        "worst_slab_coverage": worst_coverage,
        "max_coverage_deviation": float(max(abs(c - nominal) for c in coverages)),
    }


def calibration_error(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """
    Calibration error: abs(empirical coverage − nominal coverage).

    Values near 0 indicate well-calibrated intervals.
    """
    empirical_coverage = compute_picp(lower, upper, y_true)
    nominal_coverage = 1.0 - alpha
    return float(abs(empirical_coverage - nominal_coverage))


_SEASONAL_PERIOD_BY_FREQ = {
    "h": 24,     # hourly data -> daily seasonality
    "t": 96,     # 15-minute data -> daily seasonality (4 * 24)
    "d": 7,      # daily data -> weekly seasonality
    "w": 52,     # weekly data -> yearly seasonality
}


def seasonal_period_for_freq(freq: str) -> int:
    """Map a dataset's sampling frequency to its naive-seasonal lag for MSIS scaling."""
    key = freq.lower()
    if key not in _SEASONAL_PERIOD_BY_FREQ:
        raise ValueError(f"No seasonal period configured for freq={freq!r}. Known: {sorted(_SEASONAL_PERIOD_BY_FREQ)}.")
    return _SEASONAL_PERIOD_BY_FREQ[key]


def mean_scaled_interval_score(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    y_train: np.ndarray,
    seasonal_period: int,
    alpha: float = 0.1,
) -> float:
    """
    Mean Scaled Interval Score (MSIS): the Winkler interval score scaled by the
    in-sample seasonal-naive MAE, making it comparable across series of
    different scale (Gneiting & Raftery 2007; M4 competition convention).

    Computes a seasonal-naive denominator independently for each feature along
    the time axis, then averages the scaled cellwise interval score. Flattening
    a multivariate series here would mix channels and turn a time lag into a
    scalar-position lag.

    Args:
        y_train: In-sample target values with shape ``(time,)`` or
            ``(time, features)``.
        seasonal_period: Naive-forecast lag (e.g. 24 for hourly data with daily
            seasonality). Must be < len(y_train).
    """
    y_train = np.asarray(y_train, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if lower.shape != upper.shape or lower.shape != y_true.shape:
        raise ValueError("lower, upper, and y_true must have identical shapes.")
    if y_train.ndim == 1:
        y_train = y_train[:, None]
    if y_train.ndim != 2:
        raise ValueError("y_train must have shape (time,) or (time, features).")
    if lower.ndim == 1:
        lower = lower[:, None]
        upper = upper[:, None]
        y_true = y_true[:, None]
    if lower.shape[-1] != y_train.shape[-1]:
        raise ValueError(
            "Forecast feature count must match y_train; "
            f"got {lower.shape[-1]} and {y_train.shape[-1]}."
        )
    if seasonal_period <= 0 or seasonal_period >= y_train.shape[0]:
        raise ValueError(
            f"seasonal_period must satisfy 0 < seasonal_period < len(y_train); "
            f"got seasonal_period={seasonal_period}, len(y_train)={y_train.shape[0]}."
        )
    denominators = np.mean(
        np.abs(y_train[seasonal_period:] - y_train[:-seasonal_period]), axis=0
    )
    if np.any(denominators <= 1e-8):
        raise ValueError("Seasonal-naive scaling denominator is ~0; MSIS is undefined for a constant series.")
    width = upper - lower
    penalty_low = (2.0 / alpha) * np.maximum(lower - y_true, 0)
    penalty_high = (2.0 / alpha) * np.maximum(y_true - upper, 0)
    return float(np.mean((width + penalty_low + penalty_high) / denominators))
