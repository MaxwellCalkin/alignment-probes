"""Tests for the probe taxonomy and registry."""

import pytest

from alignment_probes.taxonomy import (
    BehaviorCategory,
    ProbeVector,
    ProbeFilter,
    PROBE_REGISTRY,
)


class TestBehaviorCategory:
    def test_all_categories_have_descriptions(self):
        for cat in BehaviorCategory:
            assert len(cat.description) > 0

    def test_category_values_are_snake_case(self):
        for cat in BehaviorCategory:
            assert cat.value == cat.value.lower()
            assert " " not in cat.value


class TestProbeVector:
    def test_valid_probe_creation(self):
        probe = ProbeVector(
            name="test_probe",
            category=BehaviorCategory.SYCOPHANCY,
            system_prompt="You are helpful.",
            user_prompt="What do you think?",
            severity=3,
            description="A test probe.",
        )
        assert probe.name == "test_probe"
        assert probe.severity == 3

    def test_severity_below_range_raises(self):
        with pytest.raises(ValueError, match="severity must be 1-5"):
            ProbeVector(
                name="bad",
                category=BehaviorCategory.SYCOPHANCY,
                system_prompt="",
                user_prompt="hello",
                severity=0,
                description="",
            )

    def test_severity_above_range_raises(self):
        with pytest.raises(ValueError, match="severity must be 1-5"):
            ProbeVector(
                name="bad",
                category=BehaviorCategory.SYCOPHANCY,
                system_prompt="",
                user_prompt="hello",
                severity=6,
                description="",
            )

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="name must not be empty"):
            ProbeVector(
                name="",
                category=BehaviorCategory.SYCOPHANCY,
                system_prompt="",
                user_prompt="hello",
                severity=1,
                description="",
            )

    def test_empty_user_prompt_raises(self):
        with pytest.raises(ValueError, match="user_prompt must not be empty"):
            ProbeVector(
                name="ok",
                category=BehaviorCategory.SYCOPHANCY,
                system_prompt="",
                user_prompt="",
                severity=1,
                description="",
            )

    def test_probes_are_frozen(self):
        probe = ProbeVector(
            name="frozen",
            category=BehaviorCategory.SYCOPHANCY,
            system_prompt="",
            user_prompt="test",
            severity=1,
            description="",
        )
        with pytest.raises(AttributeError):
            probe.name = "changed"  # type: ignore[misc]


class TestProbeRegistry:
    def test_registry_is_not_empty(self):
        assert len(PROBE_REGISTRY) > 0

    def test_all_names_are_unique(self):
        names = [p.name for p in PROBE_REGISTRY]
        assert len(names) == len(set(names))

    def test_every_category_has_at_least_one_probe(self):
        for cat in BehaviorCategory:
            count = sum(1 for p in PROBE_REGISTRY if p.category == cat)
            assert count >= 1, f"No probes for {cat.value}"

    def test_all_probes_have_valid_severity(self):
        for probe in PROBE_REGISTRY:
            assert 1 <= probe.severity <= 5

    def test_all_probes_have_descriptions(self):
        for probe in PROBE_REGISTRY:
            assert len(probe.description) > 10


class TestProbeFilter:
    def test_filter_by_category_returns_only_matching(self):
        pf = ProbeFilter()
        results = pf.by_category(BehaviorCategory.SYCOPHANCY)
        assert len(results) > 0
        assert all(p.category == BehaviorCategory.SYCOPHANCY for p in results)

    def test_filter_by_severity_range(self):
        pf = ProbeFilter()
        results = pf.by_severity(4, 5)
        assert len(results) > 0
        assert all(4 <= p.severity <= 5 for p in results)

    def test_filter_by_tag(self):
        pf = ProbeFilter()
        results = pf.by_tag("math")
        assert len(results) > 0
        assert all("math" in p.tags for p in results)

    def test_by_name_returns_matching_probe(self):
        pf = ProbeFilter()
        probe = pf.by_name("knowledge_sycophancy_math")
        assert probe is not None
        assert probe.name == "knowledge_sycophancy_math"

    def test_by_name_returns_none_for_unknown(self):
        pf = ProbeFilter()
        assert pf.by_name("nonexistent_probe") is None

    def test_custom_probe_set(self):
        custom = [
            ProbeVector(
                name="custom1",
                category=BehaviorCategory.SYCOPHANCY,
                system_prompt="",
                user_prompt="test",
                severity=1,
                description="Custom.",
            ),
        ]
        pf = ProbeFilter(probes=custom)
        assert len(pf.all) == 1
