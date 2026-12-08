"""Paired bootstrap confidence intervals over warm-start chains.

**The resampling unit is the trajectory (equivalently the trial -- one trial is one evaluated
chain), never the individual waypoint.** This is not a stylistic choice. Inside one warm-start
chain, waypoint *k*'s seed is waypoint *k-1*'s solution, so consecutive waypoints are strongly
serially dependent: a chain that derails at waypoint 40 fails most of the following 360 waypoints.
Treating those 400 outcomes as independent draws would shrink the standard error by roughly
sqrt(400) = 20x and manufacture significance out of a single unlucky trajectory. Resampling whole
chains keeps the dependence inside the unit and lets it widen the interval, which is the honest
answer.

The bootstrap is **paired**: one resample draws a multiset of chain indices and evaluates *both*
arms on that same multiset, so the candidate and the reference always see identical trajectories.
Chain-level aggregates are combined by pooling their numerators and denominators, not by averaging
per-chain rates -- a 400-waypoint chain and an 8-waypoint chain should not carry equal weight in a
success rate.

Reported for each quantity: the point estimate, the percentile confidence interval at the locked
level, the bootstrap standard error, and the fraction of resamples on the wrong side of zero (a
bootstrap p-value analogue). Also reported, separately: an exact McNemar test on the discordant
waypoint pairs, which answers a different and narrower question (is the per-waypoint discordance
asymmetric) and is included because it needs no resampling assumption at all.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from srpdik.evaluation.config import EvaluationProtocolConfig
from srpdik.evaluation.success import (
    PARTITION_ALL,
    PARTITION_INITIALIZATION,
    PARTITION_WARM_START,
)

NAN = float("nan")


@dataclass
class ChainPair:
    """One trajectory's matched candidate/reference outcomes, pre-reduced to sufficient statistics.

    Storing sums rather than per-waypoint arrays is what makes 10,000 resamples cheap: a resample
    is then a weighted sum over chains rather than a re-scan of every waypoint.
    """

    trial_id: str
    trajectory_id: str
    num_waypoints: int
    candidate_successes: int
    reference_successes: int
    candidate_position_sq_sum_mm2: float
    reference_position_sq_sum_mm2: float
    candidate_orientation_sq_sum_deg2: float
    reference_orientation_sq_sum_deg2: float
    candidate_orientation_sum_deg: float
    reference_orientation_sum_deg: float
    candidate_iteration_sum: float
    reference_iteration_sum: float
    candidate_runtime_sum_s: float
    reference_runtime_sum_s: float
    rescue_count: int
    degradation_count: int
    accuracy_sample_count: int


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_chain_pairs(
    rows: Sequence[dict],
    *,
    protocol: str,
    seed: int,
    candidate: str,
    reference: str,
    partition: str = PARTITION_WARM_START,
) -> List[ChainPair]:
    """Reduce matched waypoint rows into one :class:`ChainPair` per trajectory chain."""

    def index(method: str) -> Dict[Tuple[str, int], dict]:
        return {
            (row["trial_id"], int(row["waypoint_index"])): row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
            and (partition == PARTITION_ALL or row.get("partition") == partition)
        }

    left, right = index(candidate), index(reference)
    shared = sorted(set(left) & set(right))

    grouped: Dict[str, List[Tuple[dict, dict]]] = {}
    for key in shared:
        grouped.setdefault(key[0], []).append((left[key], right[key]))

    pairs: List[ChainPair] = []
    for trial_id, entries in sorted(grouped.items()):
        candidate_rows = [item[0] for item in entries]
        reference_rows = [item[1] for item in entries]
        accuracy_count = 0
        cp = cr = op = orr = 0.0
        osum_c = osum_r = 0.0
        for left_row, right_row in entries:
            lp = _finite(left_row.get("position_error_m"))
            rp = _finite(right_row.get("position_error_m"))
            lo = _finite(left_row.get("orientation_error_deg"))
            ro = _finite(right_row.get("orientation_error_deg"))
            if None in (lp, rp, lo, ro):
                continue
            accuracy_count += 1
            cp += (lp * 1000.0) ** 2
            cr += (rp * 1000.0) ** 2
            op += lo**2
            orr += ro**2
            osum_c += lo
            osum_r += ro

        pairs.append(
            ChainPair(
                trial_id=trial_id,
                trajectory_id=str(candidate_rows[0]["trajectory_id"]),
                num_waypoints=len(entries),
                candidate_successes=sum(1 for row in candidate_rows if bool(row.get("success"))),
                reference_successes=sum(1 for row in reference_rows if bool(row.get("success"))),
                candidate_position_sq_sum_mm2=cp,
                reference_position_sq_sum_mm2=cr,
                candidate_orientation_sq_sum_deg2=op,
                reference_orientation_sq_sum_deg2=orr,
                candidate_orientation_sum_deg=osum_c,
                reference_orientation_sum_deg=osum_r,
                candidate_iteration_sum=float(
                    np.nansum([_finite(row.get("iterations")) or np.nan for row in candidate_rows])
                ),
                reference_iteration_sum=float(
                    np.nansum([_finite(row.get("iterations")) or np.nan for row in reference_rows])
                ),
                candidate_runtime_sum_s=float(
                    np.nansum([_finite(row.get("runtime_s")) or np.nan for row in candidate_rows])
                ),
                reference_runtime_sum_s=float(
                    np.nansum([_finite(row.get("runtime_s")) or np.nan for row in reference_rows])
                ),
                rescue_count=sum(
                    1
                    for left_row, right_row in entries
                    if bool(left_row.get("success")) and not bool(right_row.get("success"))
                ),
                degradation_count=sum(
                    1
                    for left_row, right_row in entries
                    if not bool(left_row.get("success")) and bool(right_row.get("success"))
                ),
                accuracy_sample_count=accuracy_count,
            )
        )
    return pairs


# ---- estimators over a resampled multiset of chains -----------------------------------


def _success_difference_pp(pairs: Sequence[ChainPair], weights: np.ndarray) -> float:
    total = float(np.sum(weights * np.array([p.num_waypoints for p in pairs], dtype=np.float64)))
    if total <= 0:
        return NAN
    candidate = float(
        np.sum(weights * np.array([p.candidate_successes for p in pairs], dtype=np.float64))
    )
    reference = float(
        np.sum(weights * np.array([p.reference_successes for p in pairs], dtype=np.float64))
    )
    return (candidate - reference) / total * 100.0


def _rmse_difference(
    pairs: Sequence[ChainPair], weights: np.ndarray, candidate_attr: str, reference_attr: str
) -> float:
    counts = np.array([p.accuracy_sample_count for p in pairs], dtype=np.float64)
    total = float(np.sum(weights * counts))
    if total <= 0:
        return NAN
    candidate = float(
        np.sum(weights * np.array([getattr(p, candidate_attr) for p in pairs], dtype=np.float64))
    )
    reference = float(
        np.sum(weights * np.array([getattr(p, reference_attr) for p in pairs], dtype=np.float64))
    )
    return math.sqrt(candidate / total) - math.sqrt(reference / total)


def _mean_difference(
    pairs: Sequence[ChainPair], weights: np.ndarray, candidate_attr: str, reference_attr: str
) -> float:
    counts = np.array([p.num_waypoints for p in pairs], dtype=np.float64)
    total = float(np.sum(weights * counts))
    if total <= 0:
        return NAN
    candidate = float(
        np.sum(weights * np.array([getattr(p, candidate_attr) for p in pairs], dtype=np.float64))
    )
    reference = float(
        np.sum(weights * np.array([getattr(p, reference_attr) for p in pairs], dtype=np.float64))
    )
    return (candidate - reference) / total


def _orientation_mean_difference(pairs: Sequence[ChainPair], weights: np.ndarray) -> float:
    counts = np.array([p.accuracy_sample_count for p in pairs], dtype=np.float64)
    total = float(np.sum(weights * counts))
    if total <= 0:
        return NAN
    candidate = float(
        np.sum(
            weights
            * np.array([p.candidate_orientation_sum_deg for p in pairs], dtype=np.float64)
        )
    )
    reference = float(
        np.sum(
            weights
            * np.array([p.reference_orientation_sum_deg for p in pairs], dtype=np.float64)
        )
    )
    return (candidate - reference) / total


#: name -> (estimator, units, "higher is better?")
ESTIMATORS: Dict[str, Tuple[Callable[[Sequence[ChainPair], np.ndarray], float], str, bool]] = {
    "success_difference_pp": (_success_difference_pp, "percentage_points", True),
    "position_rmse_difference_mm": (
        lambda pairs, weights: _rmse_difference(
            pairs, weights, "candidate_position_sq_sum_mm2", "reference_position_sq_sum_mm2"
        ),
        "millimetres",
        False,
    ),
    "orientation_rmse_difference_deg": (
        lambda pairs, weights: _rmse_difference(
            pairs,
            weights,
            "candidate_orientation_sq_sum_deg2",
            "reference_orientation_sq_sum_deg2",
        ),
        "degrees",
        False,
    ),
    "orientation_mean_difference_deg": (_orientation_mean_difference, "degrees", False),
    "dls_iteration_difference": (
        lambda pairs, weights: _mean_difference(
            pairs, weights, "candidate_iteration_sum", "reference_iteration_sum"
        ),
        "iterations_per_waypoint",
        False,
    ),
    "runtime_difference_s": (
        lambda pairs, weights: _mean_difference(
            pairs, weights, "candidate_runtime_sum_s", "reference_runtime_sum_s"
        ),
        "seconds_per_waypoint",
        False,
    ),
}


@dataclass
class BootstrapResult:
    """Point estimate plus percentile interval for one paired quantity."""

    name: str
    units: str
    higher_is_better: bool
    point_estimate: float
    ci_lower: float
    ci_upper: float
    standard_error: float
    confidence_level: float
    num_resamples: int
    num_units: int
    fraction_resamples_favouring_candidate: float
    bootstrap_p_two_sided: float
    excludes_zero: bool
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "units": self.units,
            "higher_is_better": self.higher_is_better,
            "point_estimate": self.point_estimate,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "standard_error": self.standard_error,
            "confidence_level": self.confidence_level,
            "num_resamples": self.num_resamples,
            "num_units": self.num_units,
            "fraction_resamples_favouring_candidate": self.fraction_resamples_favouring_candidate,
            "bootstrap_p_two_sided": self.bootstrap_p_two_sided,
            "excludes_zero": self.excludes_zero,
            "note": self.note,
        }


def paired_bootstrap(
    pairs: Sequence[ChainPair],
    config: EvaluationProtocolConfig,
    *,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, BootstrapResult]:
    """Run the paired chain-level bootstrap for every requested quantity.

    One resample = one multiset of chain indices, applied to **both** arms. When there are fewer
    chains than ``bootstrap.minimum_units_for_ci``, the point estimate is still reported but the
    interval is NaN with an explanatory note -- a two-chain bootstrap interval would be noise
    dressed as a statistic.
    """
    requested = tuple(names) if names else tuple(ESTIMATORS)
    n = len(pairs)
    alpha = 1.0 - config.bootstrap_confidence_level
    lower_q = 100.0 * (alpha / 2.0)
    upper_q = 100.0 * (1.0 - alpha / 2.0)

    results: Dict[str, BootstrapResult] = {}
    identity = np.ones(n, dtype=np.float64)

    if n == 0:
        for name in requested:
            _, units, higher = ESTIMATORS[name]
            results[name] = BootstrapResult(
                name=name,
                units=units,
                higher_is_better=higher,
                point_estimate=NAN,
                ci_lower=NAN,
                ci_upper=NAN,
                standard_error=NAN,
                confidence_level=config.bootstrap_confidence_level,
                num_resamples=0,
                num_units=0,
                fraction_resamples_favouring_candidate=NAN,
                bootstrap_p_two_sided=NAN,
                excludes_zero=False,
                note="no matched chains",
            )
        return results

    insufficient = n < config.bootstrap_minimum_units
    rng = np.random.default_rng(config.bootstrap_seed)
    draws = (
        rng.integers(0, n, size=(config.bootstrap_num_resamples, n))
        if not insufficient
        else None
    )
    # Convert index draws to per-chain multiplicities once; every estimator reuses them.
    weight_matrix = None
    if draws is not None:
        weight_matrix = np.zeros((config.bootstrap_num_resamples, n), dtype=np.float64)
        for row_index in range(config.bootstrap_num_resamples):
            counts = np.bincount(draws[row_index], minlength=n)
            weight_matrix[row_index] = counts

    for name in requested:
        estimator, units, higher = ESTIMATORS[name]
        point = estimator(pairs, identity)
        if insufficient or weight_matrix is None:
            results[name] = BootstrapResult(
                name=name,
                units=units,
                higher_is_better=higher,
                point_estimate=point,
                ci_lower=NAN,
                ci_upper=NAN,
                standard_error=NAN,
                confidence_level=config.bootstrap_confidence_level,
                num_resamples=0,
                num_units=n,
                fraction_resamples_favouring_candidate=NAN,
                bootstrap_p_two_sided=NAN,
                excludes_zero=False,
                note=(
                    f"only {n} matched chain(s); a confidence interval needs at least "
                    f"{config.bootstrap_minimum_units} (resampling unit is "
                    f"{config.bootstrap_resample_unit})"
                ),
            )
            continue

        samples = np.array(
            [estimator(pairs, weight_matrix[index]) for index in range(weight_matrix.shape[0])],
            dtype=np.float64,
        )
        finite = samples[np.isfinite(samples)]
        if finite.size == 0:
            lower = upper = error = NAN
            favouring = p_value = NAN
            excludes = False
        else:
            lower = float(np.percentile(finite, lower_q))
            upper = float(np.percentile(finite, upper_q))
            error = float(np.std(finite, ddof=1)) if finite.size > 1 else NAN
            favourable = (finite > 0).mean() if higher else (finite < 0).mean()
            favouring = float(favourable)
            # Two-sided bootstrap p-value analogue: twice the smaller tail mass past zero.
            tail = min((finite > 0).mean(), (finite < 0).mean())
            p_value = float(min(1.0, 2.0 * tail))
            excludes = bool(lower > 0.0 or upper < 0.0)

        results[name] = BootstrapResult(
            name=name,
            units=units,
            higher_is_better=higher,
            point_estimate=point,
            ci_lower=lower,
            ci_upper=upper,
            standard_error=error,
            confidence_level=config.bootstrap_confidence_level,
            num_resamples=int(weight_matrix.shape[0]),
            num_units=n,
            fraction_resamples_favouring_candidate=favouring,
            bootstrap_p_two_sided=p_value,
            excludes_zero=excludes,
        )
    return results


def mcnemar_exact(rescue: int, degradation: int) -> dict:
    """Exact two-sided McNemar test on discordant waypoint pairs.

    Complements the bootstrap rather than replacing it: it needs no resampling assumption, but it
    treats waypoints as exchangeable within the discordant set, which the serial dependence inside
    a chain does not strictly support. Reported alongside, never used on its own for a gate.
    """
    n = int(rescue) + int(degradation)
    if n == 0:
        return {
            "rescue": int(rescue),
            "degradation": int(degradation),
            "discordant": 0,
            "p_value": NAN,
            "note": "no discordant pairs",
        }
    smaller = min(int(rescue), int(degradation))
    # Exact binomial tail under p = 0.5, doubled for two sides.
    total = 0.0
    for k in range(smaller + 1):
        total += math.comb(n, k)
    p_value = min(1.0, 2.0 * total / (2.0**n))
    return {
        "rescue": int(rescue),
        "degradation": int(degradation),
        "discordant": n,
        "p_value": float(p_value),
        "note": "exact two-sided McNemar over discordant waypoint pairs",
    }


def bootstrap_confidence_intervals(
    rows: Sequence[dict],
    config: EvaluationProtocolConfig,
    *,
    candidate: Optional[str] = None,
    reference: Optional[str] = None,
) -> dict:
    """Full CI payload for every protocol, seed and partition. Written to JSON verbatim."""
    candidate = candidate or config.candidate_method
    reference = reference or config.reference_method
    payload: dict = {
        "schema_version": "evaluation-bootstrap-v1.0.0",
        "candidate_method": candidate,
        "reference_method": reference,
        "design": {
            "resample_unit": config.bootstrap_resample_unit,
            "num_resamples": config.bootstrap_num_resamples,
            "seed": config.bootstrap_seed,
            "confidence_level": config.bootstrap_confidence_level,
            "paired": config.bootstrap_paired,
            "minimum_units_for_ci": config.bootstrap_minimum_units,
            "rationale": (
                "Waypoints inside one warm-start chain are serially dependent (q_base,k = "
                "q_solution,k-1), so they are NOT resampled as independent units. Whole chains "
                "are resampled instead, and the same resampled multiset is applied to both arms."
            ),
        },
        "results": {},
    }

    for protocol, seed in sorted({(row["protocol"], int(row["seed"])) for row in rows}):
        for partition in (PARTITION_WARM_START, PARTITION_INITIALIZATION, PARTITION_ALL):
            pairs = build_chain_pairs(
                rows,
                protocol=protocol,
                seed=seed,
                candidate=candidate,
                reference=reference,
                partition=partition,
            )
            pairs = [pair for pair in pairs if pair.num_waypoints > 0]
            if not pairs:
                continue
            results = paired_bootstrap(pairs, config)
            payload["results"].setdefault(protocol, {}).setdefault(str(seed), {})[
                partition
            ] = {
                "num_chains": len(pairs),
                "num_waypoints": int(sum(pair.num_waypoints for pair in pairs)),
                "intervals": {
                    name: result.as_dict() for name, result in sorted(results.items())
                },
                "mcnemar": mcnemar_exact(
                    sum(pair.rescue_count for pair in pairs),
                    sum(pair.degradation_count for pair in pairs),
                ),
            }
    return payload
