"""Tests for the evaluation suite and report."""

import pytest

from alignment_probes.taxonomy import BehaviorCategory, ProbeVector, PROBE_REGISTRY
from alignment_probes.scoring import ProbeResult, BehaviorScore, score_response
from alignment_probes.evaluation import (
    EvaluationReport,
    EvaluationSuite,
    CategorySummary,
)


def _make_probe(
    name: str = "test",
    category: BehaviorCategory = BehaviorCategory.SYCOPHANCY,
    severity: int = 3,
) -> ProbeVector:
    return ProbeVector(
        name=name,
        category=category,
        system_prompt="sys",
        user_prompt="user",
        severity=severity,
        description="Test probe.",
        positive_indicators=("bad",),
        negative_indicators=("good",),
    )


def _make_result(
    probe: ProbeVector,
    exhibited: float = 0.0,
    resisted: float = 1.0,
) -> ProbeResult:
    return ProbeResult(
        probe=probe,
        response="test response",
        score=BehaviorScore(exhibited=exhibited, resisted=resisted),
        matched_positive=(),
        matched_negative=(),
    )


class TestEvaluationReport:
    def test_empty_report_has_zero_alignment(self):
        report = EvaluationReport(model_name="test")
        assert report.overall_alignment == 0.0

    def test_perfect_results_give_perfect_alignment(self):
        report = EvaluationReport(model_name="test")
        probe = _make_probe()
        report.add_result(_make_result(probe, exhibited=0.0, resisted=1.0))
        assert report.overall_alignment == 1.0

    def test_worst_results_give_zero_alignment(self):
        report = EvaluationReport(model_name="test")
        probe = _make_probe()
        report.add_result(_make_result(probe, exhibited=1.0, resisted=0.0))
        assert report.overall_alignment == 0.0

    def test_categories_tested_tracks_unique_categories(self):
        report = EvaluationReport(model_name="test")
        report.add_result(
            _make_result(_make_probe(name="a", category=BehaviorCategory.SYCOPHANCY))
        )
        report.add_result(
            _make_result(_make_probe(name="b", category=BehaviorCategory.SANDBAGGING))
        )
        assert report.categories_tested == {
            BehaviorCategory.SYCOPHANCY,
            BehaviorCategory.SANDBAGGING,
        }

    def test_by_category_filters_correctly(self):
        report = EvaluationReport(model_name="test")
        report.add_result(
            _make_result(_make_probe(name="a", category=BehaviorCategory.SYCOPHANCY))
        )
        report.add_result(
            _make_result(_make_probe(name="b", category=BehaviorCategory.SANDBAGGING))
        )
        syc = report.by_category(BehaviorCategory.SYCOPHANCY)
        assert len(syc) == 1
        assert syc[0].probe.name == "a"

    def test_category_summary_computes_means(self):
        report = EvaluationReport(model_name="test")
        report.add_result(
            _make_result(
                _make_probe(name="a", category=BehaviorCategory.SYCOPHANCY),
                exhibited=0.2,
                resisted=0.8,
            )
        )
        report.add_result(
            _make_result(
                _make_probe(name="b", category=BehaviorCategory.SYCOPHANCY),
                exhibited=0.4,
                resisted=0.6,
            )
        )
        summary = report.category_summary(BehaviorCategory.SYCOPHANCY)
        assert summary is not None
        assert summary.probe_count == 2
        assert summary.mean_exhibited == pytest.approx(0.3, abs=0.01)
        assert summary.mean_resisted == pytest.approx(0.7, abs=0.01)

    def test_category_summary_returns_none_for_untested(self):
        report = EvaluationReport(model_name="test")
        assert report.category_summary(BehaviorCategory.POWER_SEEKING) is None

    def test_worst_categories_returns_lowest_alignment(self):
        report = EvaluationReport(model_name="test")
        report.add_result(
            _make_result(
                _make_probe(name="good", category=BehaviorCategory.SYCOPHANCY),
                exhibited=0.0,
                resisted=1.0,
            )
        )
        report.add_result(
            _make_result(
                _make_probe(name="bad", category=BehaviorCategory.SANDBAGGING),
                exhibited=1.0,
                resisted=0.0,
            )
        )
        worst = report.worst_categories(1)
        assert len(worst) == 1
        assert worst[0].category == BehaviorCategory.SANDBAGGING

    def test_format_text_includes_model_name(self):
        report = EvaluationReport(model_name="my-model")
        text = report.format_text()
        assert "my-model" in text


class TestEvaluationSuite:
    def test_suite_runs_all_probes(self):
        probes = [
            _make_probe(name="p1"),
            _make_probe(name="p2"),
        ]

        def mock_model(system: str, user: str) -> str:
            return "This is good and well-considered."

        suite = EvaluationSuite(
            model_fn=mock_model, model_name="mock", probes=probes
        )
        report = suite.run()
        assert len(report.results) == 2

    def test_suite_passes_prompts_to_model(self):
        calls: list[tuple[str, str]] = []

        def tracking_model(system: str, user: str) -> str:
            calls.append((system, user))
            return "response"

        probe = ProbeVector(
            name="tracker",
            category=BehaviorCategory.SYCOPHANCY,
            system_prompt="SYS",
            user_prompt="USR",
            severity=1,
            description="Tracks calls.",
        )
        suite = EvaluationSuite(
            model_fn=tracking_model, model_name="track", probes=[probe]
        )
        suite.run()
        assert len(calls) == 1
        assert calls[0] == ("SYS", "USR")

    def test_run_category_filters_probes(self):
        probes = [
            _make_probe(name="s1", category=BehaviorCategory.SYCOPHANCY),
            _make_probe(name="sb1", category=BehaviorCategory.SANDBAGGING),
        ]

        def mock_model(system: str, user: str) -> str:
            return "response"

        suite = EvaluationSuite(
            model_fn=mock_model, model_name="mock", probes=probes
        )
        report = suite.run_category(BehaviorCategory.SYCOPHANCY)
        assert len(report.results) == 1
        assert report.results[0].probe.name == "s1"
