"""Dataset-v2 model evaluation: compare a trained SR-PPO-DLS artifact against pure warm-start DLS.

This package is the evaluation counterpart to ``srpdik.training``. It takes a *finished* training
artifact (a Kaggle export ZIP or an unpacked directory), re-derives everything it needs from the
artifact's own bytes, and scores the trained policy against pure locked DLS on identical paired
samples from the Dataset v2 development split.

Deliberate properties:

- **Artifact-agnostic.** The same code path evaluates an h1, h8, h32, h128 or h400 artifact, and
  single- or multi-seed artifacts. Nothing assumes a particular curriculum depth, timestep count,
  or that the policy improves on DLS at all -- a regression is a valid, reportable outcome.
- **Success is recomputed.** The official tier for this protocol is 6 mm / 10 deg, applied to the
  recorded pose errors, not read off the solver's own strict termination flag.
- **pure_dls is its own pass.** It runs its own warm-start chain from the trial's ``q_initial``
  and never reads the trained chain's state; the trained chain likewise never reads a pure_dls
  solution. Anything less is not a paired comparison.
- **Development only.** ``validation`` needs explicit authorization and ``frozen_test`` has no
  code path here at all.
"""

from srpdik.evaluation.config import (
    EvaluationProtocolConfig,
    KaggleEvaluationRuntime,
    load_evaluation_config,
    load_kaggle_runtime,
)

__all__ = [
    "EvaluationProtocolConfig",
    "KaggleEvaluationRuntime",
    "load_evaluation_config",
    "load_kaggle_runtime",
]
