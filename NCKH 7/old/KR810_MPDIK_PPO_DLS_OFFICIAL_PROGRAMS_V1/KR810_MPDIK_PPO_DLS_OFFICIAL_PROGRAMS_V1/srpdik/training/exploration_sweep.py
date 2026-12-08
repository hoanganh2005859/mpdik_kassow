"""Exploration (``log_std_init``) calibration sweep -- session 3.

The smoke run (session 2) found the default ``log_std_init = 0.0`` (unit Gaussian std on a
bounded ``[-1,1]^7`` action) saturating 32.7% of joint commands and pushing the safety filter to
fall back on 70.3% of training steps, while the same policy's *deterministic* action was far
milder -- evidence that the policy was learning mostly from the fallback branch rather than from
accepted proposals. This module runs a controlled sweep that isolates ``log_std_init`` as the
only varying input: every candidate shares the same base config (env, sampler pool, curriculum
budget, seed) and the same paired-evaluation protocol (episode set, seed). Reward, safety and DLS
configuration are untouched, by instruction -- confounding an exploration-scale change with a
reward-shaping change in the same experiment would make neither conclusion attributable.

Two distinct notions of "stochastic behaviour" are reported and kept separate:

- **Training-time** fallback/saturation, read directly off the candidate's own
  ``safety_metrics.csv``/``action_metrics.csv`` -- what the optimizer actually saw during the
  run, comparable to the session-2 smoke numbers.
- **Post-training paired-evaluation** stochastic sampling on the frozen policy, over the *same*
  fixed development episode set used for the deterministic arm -- a diagnostic, never a
  selection criterion (session instruction: stochastic method D is diagnostics only).

Candidate selection uses :func:`srpdik.training.candidate_selection.select_best_candidate` against
the **deterministic** paired-evaluation numbers, never against training-time stochastic behaviour
or mean reward alone.
"""

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from srpdik.training.action_diagnostics import learned_log_std
from srpdik.training.candidate_selection import select_best_candidate, selection_record
from srpdik.training.config import load_training_config
from srpdik.training.logging_io import CsvLog
from srpdik.training.paired_evaluation import (
    ALL_METHODS,
    METHOD_DETERMINISTIC,
    METHOD_STOCHASTIC,
    PairedDevEvaluator,
    aggregate_paired_results,
    verify_zero_action_identity,
)
from srpdik.training.trainer import Trainer
from srpdik.utils.json_io import dump_json, load_json

SWEEP_SUMMARY_COLUMNS = (
    "candidate_id",
    "log_std_init",
    "sigma",
    "learned_sigma_mean",
    "stochastic_fallback_rate_train",
    "stochastic_saturation_rate_train",
    "stochastic_fallback_rate_eval",
    "stochastic_saturation_rate_eval",
    "deterministic_fallback_rate",
    "deterministic_saturation_rate",
    "rescue_rate",
    "degradation_rate",
    "standard_success_rate",
    "mean_action_norm_deterministic",
    "mean_action_norm_stochastic",
    "mean_iteration_delta",
    "entropy_loss",
    "approx_kl",
    "policy_gradient_loss",
    "value_loss",
    "non_finite_count",
    "train_elapsed_s",
    "selected",
)


def candidate_id_for(log_std_init: float) -> str:
    sign = "m" if log_std_init < 0 else "p"
    return f"log_std_{sign}{abs(log_std_init):.2f}"


def sigma_of(log_std_init: float) -> float:
    return float(np.exp(log_std_init))


def build_candidate_config_payload(base_config_path: Union[str, Path], log_std_init: float) -> dict:
    """The base config with only ``policy.log_std_init`` changed."""
    raw = copy.deepcopy(load_json(base_config_path))
    if "policy" not in raw:
        raise KeyError(f"{base_config_path}: no inline 'policy' block to override log_std_init on")
    raw["policy"] = dict(raw["policy"])
    raw["policy"]["log_std_init"] = float(log_std_init)
    return raw


def _bool_rate(rows: List[dict], column: str) -> float:
    values = [row.get(column) for row in rows if row.get(column) not in (None, "")]
    if not values:
        return float("nan")
    flags = [str(v).strip().lower() in ("true", "1") for v in values]
    return float(np.mean(flags))


def _mean_column(rows: List[dict], column: str) -> float:
    values = []
    for row in rows:
        raw = row.get(column)
        if raw in (None, ""):
            continue
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            continue
    return float(np.mean(values)) if values else float("nan")


def _training_time_stats(trainer: Trainer) -> dict:
    """Training-time (stochastic) exploration stats, read off this run's own CSV logs."""
    stats: Dict[str, object] = {}
    action_log = trainer.logs.get("action_metrics")
    safety_log = trainer.logs.get("safety_metrics")
    training_log = trainer.logs.get("training_metrics")

    if action_log is not None:
        rows = action_log.read_rows()
        stats["stochastic_saturation_rate_train"] = _mean_column(rows, "saturation_rate")
        stats["stochastic_mean_action_norm_train"] = _mean_column(rows, "action_norm")
    if safety_log is not None:
        rows = safety_log.read_rows()
        stats["stochastic_fallback_rate_train"] = _bool_rate(rows, "fallback_used")
    if training_log is not None:
        rows = training_log.read_rows()
        last = rows[-1] if rows else {}
        for key in ("entropy_loss", "approx_kl", "policy_gradient_loss", "value_loss", "std"):
            value = last.get(key)
            stats[key] = float(value) if value not in (None, "") else float("nan")
    return stats


def run_sweep(
    *,
    dataset_root: Union[str, Path],
    base_config_path: Union[str, Path],
    output_dir: Union[str, Path],
    log_std_values: Sequence[float],
    seed: int = 42,
    paired_eval_episodes: int = 10,
    paired_eval_horizon: int = 4,
    paired_eval_seed: int = 9001,
) -> Dict[str, object]:
    """Train and paired-evaluate one candidate per ``log_std_values`` entry.

    Every candidate is written to its own config file under ``<output_dir>/configs`` and trained
    into its own run directory under ``<output_dir>/<candidate_id>`` -- both real artifacts, not
    scratch state, so any candidate's full training log is inspectable afterward.
    """
    output_dir = Path(output_dir)
    configs_dir = output_dir / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    candidates: List[dict] = []
    zero_action_identity: Optional[dict] = None

    for value in log_std_values:
        candidate_id = candidate_id_for(value)
        payload = build_candidate_config_payload(base_config_path, value)
        candidate_config_path = configs_dir / f"{candidate_id}.json"
        dump_json(candidate_config_path, payload)

        run_output = output_dir / candidate_id
        config = load_training_config(candidate_config_path, overrides={"seed": seed})

        trainer = Trainer(
            dataset_root,
            config,
            run_output,
            command=[
                "python", "-m", "srpdik.cli.sweep_log_std",
                "--log-std-init", str(value),
            ],
            overwrite=True,
        )
        started = time.perf_counter()
        trainer.prepare()
        result = trainer.run()
        train_elapsed = time.perf_counter() - started

        evaluator = PairedDevEvaluator(
            dataset_root,
            trainer.env_config,
            trainer.dataset,
            num_episodes=paired_eval_episodes,
            horizon=paired_eval_horizon,
            initialization_episode_fraction=0.5,
            seed=paired_eval_seed,
            trajectory_limit=config.sampler.trajectory_limit,
            trial_limit=config.sampler.trial_limit,
            max_burn_in_waypoints=config.sampler.max_burn_in_waypoints,
        )
        methods = ALL_METHODS if zero_action_identity is None else (
            METHOD_DETERMINISTIC,
            METHOD_STOCHASTIC,
        )
        rows = evaluator.run(model=trainer.model, methods=methods, normalizer=trainer.normalizer)
        if zero_action_identity is None:
            zero_action_identity = verify_zero_action_identity(rows)

        aggregate = aggregate_paired_results(rows)
        deterministic = aggregate.get(METHOD_DETERMINISTIC, {"num_steps": 0})
        stochastic_eval = aggregate.get(METHOD_STOCHASTIC, {"num_steps": 0})

        training_time = _training_time_stats(trainer)
        log_std_learned = learned_log_std(trainer.model)
        non_finite_count = trainer.recorder.non_finite_rewards if trainer.recorder is not None else 0

        all_finite = (
            bool(result.ok)
            and non_finite_count == 0
            and bool(deterministic.get("num_steps", 0))
            and np.isfinite(deterministic.get("degradation_rate", float("nan")))
        )

        candidates.append(
            {
                "candidate_id": candidate_id,
                "log_std_init": float(value),
                "sigma": sigma_of(value),
                "learned_log_std": log_std_learned,
                "learned_sigma_mean": float(np.mean(np.exp(log_std_learned))),
                "train_elapsed_s": train_elapsed,
                "train_ok": bool(result.ok),
                "train_violations": list(result.violations),
                "non_finite_count": int(non_finite_count),
                "all_metrics_finite": bool(all_finite),
                "final_evaluation_mean_reward": (
                    float(result.final_evaluation.get("mean_reward", float("nan")))
                    if result.final_evaluation
                    else float("nan")
                ),
                "deterministic": deterministic,
                "stochastic_eval": stochastic_eval,
                "training_time": training_time,
            }
        )
        trainer.close()

    ranking_input = [
        (
            c["candidate_id"],
            {
                "all_metrics_finite": c["all_metrics_finite"],
                "degradation_rate": c["deterministic"].get("degradation_rate", float("nan")),
                "standard_success_rate": c["deterministic"].get("standard_success_rate", float("nan")),
                "rescue_rate": c["deterministic"].get("rescue_rate", float("nan")),
                "safety_fallback_rate": c["deterministic"].get("safety_fallback_rate", float("nan")),
                "action_saturation_rate": c["deterministic"].get("action_saturation_rate", float("nan")),
                "mean_iteration_delta": c["deterministic"].get("mean_iteration_delta", float("nan")),
                "mean_reward": c["final_evaluation_mean_reward"],
            },
        )
        for c in candidates
    ]
    best_id, _best_summary, _best_key = select_best_candidate(ranking_input)
    record = selection_record(ranking_input, selected_id=best_id)

    return {
        "candidates": candidates,
        "zero_action_identity": zero_action_identity,
        "selected_candidate_id": best_id,
        "selection_record": record,
    }


def sweep_summary_rows(sweep_result: dict) -> List[dict]:
    """Flatten :func:`run_sweep`'s result into ``sweep_summary.csv`` rows."""
    selected = sweep_result["selected_candidate_id"]
    rows = []
    for candidate in sweep_result["candidates"]:
        deterministic = candidate["deterministic"]
        stochastic_eval = candidate["stochastic_eval"]
        training_time = candidate["training_time"]
        rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "log_std_init": candidate["log_std_init"],
                "sigma": candidate["sigma"],
                "learned_sigma_mean": candidate["learned_sigma_mean"],
                "stochastic_fallback_rate_train": training_time.get("stochastic_fallback_rate_train"),
                "stochastic_saturation_rate_train": training_time.get(
                    "stochastic_saturation_rate_train"
                ),
                "stochastic_fallback_rate_eval": stochastic_eval.get("safety_fallback_rate"),
                "stochastic_saturation_rate_eval": stochastic_eval.get("action_saturation_rate"),
                "deterministic_fallback_rate": deterministic.get("safety_fallback_rate"),
                "deterministic_saturation_rate": deterministic.get("action_saturation_rate"),
                "rescue_rate": deterministic.get("rescue_rate"),
                "degradation_rate": deterministic.get("degradation_rate"),
                "standard_success_rate": deterministic.get("standard_success_rate"),
                "mean_action_norm_deterministic": deterministic.get("mean_action_norm"),
                "mean_action_norm_stochastic": training_time.get("stochastic_mean_action_norm_train"),
                "mean_iteration_delta": deterministic.get("mean_iteration_delta"),
                "entropy_loss": training_time.get("entropy_loss"),
                "approx_kl": training_time.get("approx_kl"),
                "policy_gradient_loss": training_time.get("policy_gradient_loss"),
                "value_loss": training_time.get("value_loss"),
                "non_finite_count": candidate["non_finite_count"],
                "train_elapsed_s": candidate["train_elapsed_s"],
                "selected": candidate["candidate_id"] == selected,
            }
        )
    return rows


def write_sweep_artifacts(output_dir: Union[str, Path], sweep_result: dict) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_log = CsvLog(output_dir / "sweep_summary.csv", SWEEP_SUMMARY_COLUMNS)
    for row in sweep_summary_rows(sweep_result):
        summary_log.write(row)

    dump_json(
        output_dir / "selected_candidate.json",
        {
            "selected_candidate_id": sweep_result["selected_candidate_id"],
            "selection_record": sweep_result["selection_record"],
            "zero_action_identity": sweep_result["zero_action_identity"],
        },
    )
    dump_json(output_dir / "sweep_full_result.json", sweep_result)
