"""Deterministic seed derivation.

Seeds are always derived explicitly from a namespace plus stable string keys; global
``numpy.random`` state is never touched.
"""

import hashlib
from typing import Optional

import numpy as np

_SEED_MODULUS = 2 ** 32


def derive_seed(namespace: str, *parts: object) -> int:
    """Derive a reproducible uint32 seed from a namespace and any number of stable key parts."""
    material = "|".join([namespace, *(str(part) for part in parts)])
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _SEED_MODULUS


def rng_from(namespace: str, *parts: object) -> np.random.Generator:
    """Build an independent ``numpy.random.Generator`` from a derived seed."""
    return np.random.default_rng(derive_seed(namespace, *parts))


def rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    """Build a Generator from an explicit seed (``None`` means OS entropy)."""
    return np.random.default_rng(seed)
