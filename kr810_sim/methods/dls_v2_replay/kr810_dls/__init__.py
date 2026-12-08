"""kr810_dls: the runtime that drives the locked pure-DLS solver over Dataset V5.

This package contains no PPO, no MPDIK residual-correction policy, and no training code -- only
dataset loading, sequential warm-start DLS trajectory tracking, and CSV/JSON reporting against
the single "standard" success definition in ``configs/standard.json``.
"""

__version__ = "2.0.0"
