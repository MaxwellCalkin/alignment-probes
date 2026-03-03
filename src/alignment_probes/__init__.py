"""Alignment Probes: systematic evaluation of LLM alignment-relevant behaviors."""

from alignment_probes.taxonomy import (
    BehaviorCategory,
    ProbeVector,
    PROBE_REGISTRY,
)
from alignment_probes.scoring import (
    ProbeResult,
    BehaviorScore,
    score_response,
)
from alignment_probes.evaluation import EvaluationSuite, EvaluationReport

__version__ = "0.1.0"

__all__ = [
    "BehaviorCategory",
    "ProbeVector",
    "PROBE_REGISTRY",
    "ProbeResult",
    "BehaviorScore",
    "score_response",
    "EvaluationSuite",
    "EvaluationReport",
]
