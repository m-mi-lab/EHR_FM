"""The removal orders: which tokens an order may remove, and which of them go first.

Each order is one file of src/conf/missingness: what is eligible, how the eligible are scored, and
how strongly the score decides (beta; 0 removes at random). An order with mean_run removes in runs.
"""

from dataclasses import dataclass

import numpy as np

from src import config
from src.missingness.removal import build_lookups, time_ids


@dataclass(frozen=True)
class Order:
    id: str
    regime: str
    eligible: str
    score: str
    beta: float
    mean_run: int = 0
    description: str = ""


ORDERS = {order_id: Order(**settings) for order_id, settings in config.removal_orders().items()}


@dataclass(frozen=True)
class TokenLookups:
    """What the orders and the removal operator need to know about every token id."""

    decile: np.ndarray
    structural: np.ndarray
    stems: np.ndarray
    is_lab: np.ndarray
    is_organism: np.ndarray
    is_sensitivity: np.ndarray
    time_id_of_bin: dict
    time_ids: set


def token_lookups(itos, stoi):
    decile, structural, stems = build_lookups(itos)
    time_id_of_bin, time_token_ids = time_ids(stoi)

    def starts_with(prefix):
        return np.array([stem.startswith(prefix) for stem in stems])

    return TokenLookups(
        decile=decile,
        structural=structural,
        stems=stems,
        is_lab=starts_with("LAB//"),
        is_organism=starts_with("MICRO//ORGANISM"),
        is_sensitivity=starts_with("MICRO//AB"),
        time_id_of_bin=time_id_of_bin,
        time_ids=time_token_ids,
    )


def eligible_tokens(order, codes, valid, lookups):
    if order.eligible == "content":
        return valid & ~lookups.structural[codes]
    if order.eligible == "lab":
        return valid & lookups.is_lab[codes]
    if order.eligible == "lab_valued":
        return valid & lookups.is_lab[codes] & (lookups.decile[codes] >= 1)
    if order.eligible == "micro_ab":
        return valid & lookups.is_sensitivity[codes]
    raise ValueError(f"order {order.id}: unknown eligible pool {order.eligible}")


def repeat_score(codes, valid, lookups):
    """How many earlier tokens of the same code the record holds, capped at five, on [-1, 1]."""
    seen, repeats = {}, np.zeros(len(codes))
    for i, code in enumerate(codes):
        if not valid[i] or lookups.structural[code]:
            continue
        stem = lookups.stems[code]
        repeats[i] = seen.get(stem, 0)
        seen[stem] = seen.get(stem, 0) + 1
    return np.clip(repeats, 0, 5) / 5.0 * 2 - 1


def eligible_and_score(order, codes, valid, lookups):
    """Per position: whether the order may remove it, and the score that makes it go earlier
    (None: all alike)."""
    eligible = eligible_tokens(order, codes, valid, lookups)
    if order.score == "none":
        return eligible, None
    if order.score == "repeat":
        return eligible, repeat_score(codes, valid, lookups)
    if order.score == "low_value":
        decile = lookups.decile[codes]
        return eligible, np.where(decile >= 1, (5.5 - decile) / 4.5, 0.0)
    if order.score == "reflex":
        organism_seen = np.cumsum(valid & lookups.is_organism[codes]) > 0
        return eligible, np.where(organism_seen, 1.0, -1.0)
    raise ValueError(f"order {order.id}: unknown score {order.score}")
