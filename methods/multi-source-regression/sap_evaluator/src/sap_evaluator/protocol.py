"""Locked design constants from ``PRE_UNBLINDING_SAP_20261224.md`` (commit ``8742d747``).

Section numbers in comments refer to that plan. Every analysis function takes a
:class:`Protocol`, whose defaults are the locked values; tests may shrink it,
production runs should not change it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "B0_CONST_MEDIAN",
    "B3_MLP_SUMMARY",
    "B4_POS1D_SEQANN",
    "BENCHMARK_B_MODELS",
    "CONFIRMATORY_CONTRASTS",
    "DEFAULT_PROTOCOL",
    "M1_GRAPH_FULL",
    "M2_GRAPH_NOANN",
    "M3_GRAPH_NOCROSSEDGE",
    "ROSTER",
    "SAP_COMMIT",
    "SEEDS",
    "SECONDARY_CONTRASTS",
    "T_CRIT_REFERENCE",
    "Protocol",
    "RosterCounts",
]

#: Commit that deposited the plan this package implements.
SAP_COMMIT = "8742d747704288cb5921f99362804fcb208ba32e"

B3_MLP_SUMMARY = "B3_MLP_Summary"
B4_POS1D_SEQANN = "B4_Pos1D_SeqAnn"
M2_GRAPH_NOANN = "M2_Graph_NoAnn"
M3_GRAPH_NOCROSSEDGE = "M3_Graph_NoCrossEdge"
M1_GRAPH_FULL = "M1_Graph_Full"
#: Deterministic reference outside the scheduled roster (section 1).
B0_CONST_MEDIAN = "B0_ConstMedian"

#: Complete scheduled roster, in the order of the section 1 table.
ROSTER: tuple[str, ...] = (
    B3_MLP_SUMMARY,
    B4_POS1D_SEQANN,
    M2_GRAPH_NOANN,
    M3_GRAPH_NOCROSSEDGE,
    M1_GRAPH_FULL,
)
#: Ordered seeds of section 1.
SEEDS: tuple[int, ...] = (101, 103, 107, 109, 113, 127, 131, 137, 139)
#: The only confirmatory comparisons (section 3): ``focal - comparator``, negative favors M1.
CONFIRMATORY_CONTRASTS: tuple[tuple[str, str], ...] = (
    (M1_GRAPH_FULL, B4_POS1D_SEQANN),
    (M1_GRAPH_FULL, M3_GRAPH_NOCROSSEDGE),
)
#: Secondary contrast named in section 9 (M1 - M2 conditional on the full topology).
SECONDARY_CONTRASTS: tuple[tuple[str, str], ...] = ((M1_GRAPH_FULL, M2_GRAPH_NOANN),)
#: Models scored on Benchmark B (section 12).
BENCHMARK_B_MODELS: tuple[str, ...] = (M1_GRAPH_FULL, M2_GRAPH_NOANN, B4_POS1D_SEQANN)
#: ``t_{8, 0.9875}`` as quoted in section 7 (eight decimals); the code computes it exactly.
T_CRIT_REFERENCE = 2.75152360


@dataclass(frozen=True)
class RosterCounts:
    """Frozen cohort counts to confirm before scoring (section 1)."""

    n_rows: int
    n_families: int
    n_clusters: int


@dataclass(frozen=True)
class Protocol:
    """Every locked number the evaluator uses.

    Attributes mirror the plan: ``delta`` is the symmetric MAE margin in pp
    (section 5), ``family_alpha`` and ``n_confirmatory`` give the Bonferroni
    split (section 6), the ``bootstrap_*`` fields fix section 8, and
    ``expected_track1`` holds the section 1 cohort counts.
    """

    tracks: tuple[int, ...] = (1, 2)
    folds: tuple[int, ...] = (0, 1, 2, 3, 4)
    seeds: tuple[int, ...] = SEEDS
    roster: tuple[str, ...] = ROSTER
    deterministic_models: frozenset[str] = frozenset({B0_CONST_MEDIAN})
    confirmatory_contrasts: tuple[tuple[str, str], ...] = CONFIRMATORY_CONTRASTS
    secondary_contrasts: tuple[tuple[str, str], ...] = SECONDARY_CONTRASTS
    primary_track: int = 1
    delta: float = 0.50
    family_alpha: float = 0.05
    n_confirmatory: int = 2
    bootstrap_draws: int = 20_000
    bootstrap_entropy: int = 20261224
    bootstrap_n_streams: int = 6
    bootstrap_min_valid_fraction: float = 19_000 / 20_000
    bootstrap_percentiles: tuple[float, float] = (2.5, 97.5)
    kgram_k: int = 15
    n_calibration_folds: int = 5
    expected_track1: RosterCounts | None = field(
        default_factory=lambda: RosterCounts(n_rows=31_139, n_families=45, n_clusters=1_253)
    )

    @property
    def marginal_level(self) -> float:
        """Two-sided level of each marginal interval: ``1 - alpha / k`` (0.975)."""
        return 1.0 - self.family_alpha / self.n_confirmatory

    @property
    def t_quantile_level(self) -> float:
        """Upper-tail quantile level: ``1 - alpha / (2k)`` (0.9875)."""
        return 1.0 - self.family_alpha / (2 * self.n_confirmatory)

    @property
    def n_planned_cells(self) -> int:
        """Scheduled ``(track, fold, seed, configuration)`` cells (450)."""
        return len(self.tracks) * len(self.folds) * len(self.seeds) * len(self.roster)


DEFAULT_PROTOCOL = Protocol()
