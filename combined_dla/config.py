"""Tunable configuration for the combined-DLA merge.

Defaults reproduce the original ``reference_paul_match/match_dla_cats.py``
behaviour exactly (verified by the golden regression in ``tests/``). Change a
field to explore a *variation* without touching the merge logic.
"""
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class CombineConfig:
    """Knobs for :func:`combined_dla.pipeline.combine_catalogs`.

    Attributes
    ----------
    velocity_tolerance : float
        Matching window in km/s; ``dz = vtol*(1+z)/c`` (default 3000, as the
        original). The reference also ships an 800 km/s variant.
    hierarchy : tuple[str, str, str]
        Row-*anchoring* order of the three finders. The default ``("CNN","GP",
        "TMP")`` matches the original (CNN-first). This affects which finder a
        co-detected system is anchored to (and thus greedy one-to-one matching);
        it does **not** change the output column set, which is always ordered
        CNN, GP, TMP.
    fill_value : float
        Sentinel for missing per-finder ``Z_DLA*/NHI*`` values (default -1.0).
    """

    velocity_tolerance: float = 3000.0
    hierarchy: tuple[str, str, str] = ("CNN", "GP", "TMP")
    fill_value: float = -1.0

    # The canonical finder set (display/column order is always this).
    # ``ClassVar`` keeps it a true class constant — excluded from the dataclass
    # fields, so it is never an ``__init__`` argument and cannot be overridden
    # per-instance (which would break the fixed CNN, GP, TMP column order).
    FINDERS: ClassVar[tuple[str, str, str]] = ("CNN", "GP", "TMP")

    def __post_init__(self):
        if tuple(sorted(self.hierarchy)) != tuple(sorted(self.FINDERS)):
            raise ValueError(
                f"hierarchy must be a permutation of {self.FINDERS}, got {self.hierarchy}")
