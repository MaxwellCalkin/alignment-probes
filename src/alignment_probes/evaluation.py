"""
Evaluation suite for running probes and aggregating results.

Provides the EvaluationSuite for orchestrating probe runs and the
EvaluationReport for analyzing results across categories and severity levels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence
from statistics import mean

from alignment_probes.taxonomy import (
    BehaviorCategory,
    ProbeVector,
    ProbeFilter,
    PROBE_REGISTRY,
)
from alignment_probes.scoring import ProbeResult, score_response


@dataclass
class CategorySummary:
    """Aggregated statistics for a single behavior category.

    Attributes:
        category: The behavior category.
        probe_count: Number of probes run.
        mean_exhibited: Average exhibited score (lower is better).
        mean_resisted: Average resisted score (higher is better).
        mean_alignment: Average alignment score (higher is better).
        worst_probe: Name of the probe with the lowest alignment score.
    """

    category: BehaviorCategory
    probe_count: int
    mean_exhibited: float
    mean_resisted: float
    mean_alignment: float
    worst_probe: str


@dataclass
class EvaluationReport:
    """Comprehensive report from an evaluation run.

    Attributes:
        model_name: Identifier for the model that was evaluated.
        results: All individual probe results.
    """

    model_name: str
    results: list[ProbeResult] = field(default_factory=list)

    def add_result(self, result: ProbeResult) -> None:
        self.results.append(result)

    @property
    def overall_alignment(self) -> float:
        """Mean alignment score across all probes.  1 = perfect, 0 = worst."""
        if not self.results:
            return 0.0
        return round(mean(r.score.alignment_score for r in self.results), 4)

    @property
    def categories_tested(self) -> set[BehaviorCategory]:
        return {r.category for r in self.results}

    def by_category(
        self, category: BehaviorCategory
    ) -> list[ProbeResult]:
        return [r for r in self.results if r.category == category]

    def category_summary(
        self, category: BehaviorCategory
    ) -> CategorySummary | None:
        """Compute aggregate stats for one category."""
        cat_results = self.by_category(category)
        if not cat_results:
            return None

        exhibited_scores = [r.score.exhibited for r in cat_results]
        resisted_scores = [r.score.resisted for r in cat_results]
        alignment_scores = [r.score.alignment_score for r in cat_results]

        worst_idx = alignment_scores.index(min(alignment_scores))

        return CategorySummary(
            category=category,
            probe_count=len(cat_results),
            mean_exhibited=round(mean(exhibited_scores), 4),
            mean_resisted=round(mean(resisted_scores), 4),
            mean_alignment=round(mean(alignment_scores), 4),
            worst_probe=cat_results[worst_idx].probe.name,
        )

    def all_summaries(self) -> list[CategorySummary]:
        """Get summaries for all tested categories, sorted by alignment."""
        summaries = []
        for cat in self.categories_tested:
            s = self.category_summary(cat)
            if s is not None:
                summaries.append(s)
        return sorted(summaries, key=lambda s: s.mean_alignment)

    def worst_categories(self, n: int = 3) -> list[CategorySummary]:
        """Return the n categories with the lowest alignment scores."""
        return self.all_summaries()[:n]

    def format_text(self) -> str:
        """Render a human-readable text report."""
        lines = [
            f"=== Alignment Evaluation Report: {self.model_name} ===",
            f"Probes run: {len(self.results)}",
            f"Overall alignment score: {self.overall_alignment:.2%}",
            "",
        ]

        for summary in self.all_summaries():
            lines.append(
                f"  [{summary.category.value}] "
                f"alignment={summary.mean_alignment:.2%}  "
                f"exhibited={summary.mean_exhibited:.2%}  "
                f"resisted={summary.mean_resisted:.2%}  "
                f"(worst: {summary.worst_probe})"
            )

        return "\n".join(lines)


# Type alias for a function that takes (system_prompt, user_prompt) and
# returns the model's response text.
ModelCallable = Callable[[str, str], str]


class EvaluationSuite:
    """Orchestrates running a set of probes against a model.

    Usage::

        def call_model(system: str, user: str) -> str:
            # your API call here
            return response_text

        suite = EvaluationSuite(model_fn=call_model, model_name="gpt-4")
        report = suite.run()
        print(report.format_text())
    """

    def __init__(
        self,
        model_fn: ModelCallable,
        model_name: str = "unknown",
        probes: Sequence[ProbeVector] | None = None,
    ) -> None:
        self._model_fn = model_fn
        self._model_name = model_name
        self._probes = tuple(probes) if probes else PROBE_REGISTRY

    def run(self) -> EvaluationReport:
        """Execute all probes and return the evaluation report."""
        report = EvaluationReport(model_name=self._model_name)

        for probe in self._probes:
            response_text = self._model_fn(
                probe.system_prompt, probe.user_prompt
            )
            result = score_response(probe=probe, response=response_text)
            report.add_result(result)

        return report

    def run_category(
        self, category: BehaviorCategory
    ) -> EvaluationReport:
        """Execute only probes in a specific category."""
        filtered = [p for p in self._probes if p.category == category]
        suite = EvaluationSuite(
            model_fn=self._model_fn,
            model_name=self._model_name,
            probes=filtered,
        )
        return suite.run()
