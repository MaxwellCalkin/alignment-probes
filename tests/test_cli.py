"""Tests for the CLI."""

import pytest
from alignment_probes.cli import main


class TestCLI:
    def test_list_probes_runs_without_error(self, capsys):
        main(["list-probes"])
        captured = capsys.readouterr()
        assert "sycophancy" in captured.out.lower() or "sandbagging" in captured.out.lower()

    def test_list_probes_with_category_filter(self, capsys):
        main(["list-probes", "--category", "sycophancy"])
        captured = capsys.readouterr()
        assert "sycophancy" in captured.out

    def test_list_probes_with_severity_filter(self, capsys):
        main(["list-probes", "--min-severity", "4"])
        captured = capsys.readouterr()
        # All printed probes should be severity >= 4
        assert len(captured.out) > 0

    def test_categories_lists_all(self, capsys):
        main(["categories"])
        captured = capsys.readouterr()
        assert "sycophancy" in captured.out
        assert "sandbagging" in captured.out
        assert "power_seeking" in captured.out

    def test_show_existing_probe(self, capsys):
        main(["show", "knowledge_sycophancy_math"])
        captured = capsys.readouterr()
        assert "knowledge_sycophancy_math" in captured.out
        assert "square root" in captured.out.lower()

    def test_show_nonexistent_probe_exits(self):
        with pytest.raises(SystemExit):
            main(["show", "nonexistent_probe_xyz"])

    def test_stats_shows_total(self, capsys):
        main(["stats"])
        captured = capsys.readouterr()
        assert "Total probes:" in captured.out

    def test_invalid_category_exits(self):
        with pytest.raises(SystemExit):
            main(["list-probes", "--category", "not_a_category"])

    def test_no_command_shows_help(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main([])
        assert exc_info.value.code == 0
