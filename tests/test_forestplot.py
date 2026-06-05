"""
tests/test_forestplot.py
~~~~~~~~~~~~~~~~~~~~~~~~
Tests for model validation, CSV parsing, pooling statistics, and security.
"""

from __future__ import annotations

import csv
import io
import math
import tempfile
from pathlib import Path

import pytest

from forestplot.model import (
    Study, PlotConfig, ForestPlotError,
    parse_csv, pool_studies, _cochran_q, _i_squared, _tau_squared,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def or_studies() -> list[Study]:
    return [
        Study("Smith",  2018, 1.45, 0.98, 2.14),
        Study("Jones",  2020, 1.82, 1.21, 2.73),
        Study("Patel",  2021, 1.56, 1.10, 2.22),
        Study("Lee",    2019, 0.95, 0.61, 1.47),
        Study("Chen",   2022, 1.23, 0.87, 1.74),
    ]


@pytest.fixture
def md_studies() -> list[Study]:
    return [
        Study("Alpha", 2019, -0.45, -0.90, -0.00),
        Study("Beta",  2020, -0.62, -1.10, -0.14),
        Study("Gamma", 2021, -0.30, -0.75,  0.15),
    ]


@pytest.fixture
def or_config() -> PlotConfig:
    return PlotConfig(measure="OR")


@pytest.fixture
def md_config() -> PlotConfig:
    return PlotConfig(measure="MD")


def _write_csv(rows: list[dict], tmp_path: Path) -> Path:
    p = tmp_path / "test.csv"
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return p


# ── Study model validation ────────────────────────────────────────────────

class TestStudyValidation:
    def test_valid_study(self):
        s = Study("Smith", 2020, 1.5, 1.1, 2.0)
        assert s.label == "Smith 2020"

    def test_ci_inverted_raises(self):
        with pytest.raises(ForestPlotError, match="CI lower"):
            Study("Bad", 2020, 1.5, 2.0, 1.0)

    def test_effect_outside_ci_raises(self):
        with pytest.raises(ForestPlotError, match="must lie within"):
            Study("Bad", 2020, 3.0, 1.0, 2.0)

    def test_bad_year_raises(self):
        with pytest.raises(ForestPlotError, match="Year"):
            Study("Bad", 1800, 1.0, 0.8, 1.2)

    def test_negative_weight_raises(self):
        with pytest.raises(ForestPlotError, match="negative"):
            Study("Bad", 2020, 1.0, 0.8, 1.2, weight=-5.0)

    def test_se_computation(self):
        s = Study("Test", 2020, 1.0, 0.608, 1.649)
        # log CI: log(1.649) - log(0.608) ≈ 0.5+0.5 = 1.0, /3.92 ≈ 0.255
        assert s.se > 0

    def test_subgroup_stored(self):
        s = Study("A", 2020, 1.0, 0.8, 1.2, subgroup="RCTs")
        assert s.subgroup == "RCTs"


# ── PlotConfig validation ────────────────────────────────────────────────

class TestPlotConfig:
    def test_or_sets_log_scale(self):
        c = PlotConfig(measure="OR")
        assert c.log_scale is True
        assert c.null_value == 1.0

    def test_md_no_log_scale(self):
        c = PlotConfig(measure="MD")
        assert c.log_scale is False
        assert c.null_value == 0.0

    def test_invalid_measure_raises(self):
        with pytest.raises(ForestPlotError, match="Invalid measure"):
            PlotConfig(measure="INVALID")

    def test_invalid_method_raises(self):
        with pytest.raises(ForestPlotError, match="method"):
            PlotConfig(measure="OR", method="bayesian")

    def test_auto_xlabel_or(self):
        c = PlotConfig(measure="OR")
        assert "Odds Ratio" in c.xlabel

    def test_custom_xlabel(self):
        c = PlotConfig(measure="OR", xlabel="My Custom Label")
        assert c.xlabel == "My Custom Label"


# ── CSV parsing ──────────────────────────────────────────────────────────

class TestCSVParsing:
    def test_standard_csv(self, tmp_path):
        rows = [
            {"author": "Smith", "year": "2020", "effect": "1.5",
             "ci_lower": "1.1", "ci_upper": "2.0"},
            {"author": "Jones", "year": "2021", "effect": "0.9",
             "ci_lower": "0.6", "ci_upper": "1.3"},
        ]
        path = _write_csv(rows, tmp_path)
        studies = parse_csv(path)
        assert len(studies) == 2
        assert studies[0].author == "Smith"
        assert studies[0].effect == 1.5

    def test_optional_columns(self, tmp_path):
        rows = [
            {"author": "A", "year": "2020", "effect": "1.5",
             "ci_lower": "1.0", "ci_upper": "2.0",
             "weight": "60.0", "subgroup": "RCTs"},
        ]
        path = _write_csv(rows, tmp_path)
        studies = parse_csv(path)
        assert studies[0].weight == 60.0
        assert studies[0].subgroup == "RCTs"

    def test_missing_required_column_raises(self, tmp_path):
        rows = [{"author": "A", "year": "2020", "effect": "1.5"}]
        path = _write_csv(rows, tmp_path)
        with pytest.raises(ForestPlotError, match="missing required"):
            parse_csv(path)

    def test_non_numeric_effect_raises(self, tmp_path):
        rows = [{"author": "A", "year": "2020",
                 "effect": "abc", "ci_lower": "0.5", "ci_upper": "2.0"}]
        path = _write_csv(rows, tmp_path)
        with pytest.raises(ForestPlotError, match="not a number"):
            parse_csv(path)

    def test_empty_csv_raises(self, tmp_path):
        p = tmp_path / "empty.csv"
        p.write_text("author,year,effect,ci_lower,ci_upper\n")
        with pytest.raises(ForestPlotError, match="no data"):
            parse_csv(p)

    def test_column_aliases(self, tmp_path):
        """ci_lo / ci_hi / es aliases should be accepted."""
        rows = [{"author": "A", "year": "2020",
                 "es": "1.5", "ci_lo": "1.0", "ci_hi": "2.0"}]
        path = _write_csv(rows, tmp_path)
        studies = parse_csv(path)
        assert studies[0].effect == 1.5


# ── Pooling statistics ────────────────────────────────────────────────────

class TestPooling:
    def test_or_random_pooled(self, or_studies, or_config):
        result = pool_studies(or_studies, or_config, log_transform=True)
        # Pooled OR should be between min and max individual ORs
        assert 0.5 < result.estimate < 4.0
        assert result.ci_lower < result.estimate < result.ci_upper
        assert 0.0 <= result.i_squared <= 100.0
        assert result.method == "Random"

    def test_md_fixed_pooled(self, md_studies, md_config):
        md_config.method = "fixed"
        result = pool_studies(md_studies, md_config, log_transform=False)
        assert result.estimate < 0   # all MDs are negative
        assert result.method == "Fixed"

    def test_too_few_studies_raises(self, or_config):
        with pytest.raises(ForestPlotError, match="at least 2"):
            pool_studies([Study("A", 2020, 1.5, 1.1, 2.0)], or_config, log_transform=True)

    def test_non_positive_or_raises(self, or_config):
        studies = [
            Study("A", 2020, 0.0, 0.0, 1.0),   # zero effect — invalid for OR
            Study("B", 2021, 1.5, 1.1, 2.0),
        ]
        with pytest.raises(ForestPlotError, match="must be > 0"):
            pool_studies(studies, or_config, log_transform=True)

    def test_cochran_q_homogeneous(self):
        """When all effects are identical, Q should be ~0."""
        effects = [1.0, 1.0, 1.0]
        variances = [0.1, 0.1, 0.1]
        q, df, p = _cochran_q(effects, variances)
        assert abs(q) < 1e-10
        assert df == 2

    def test_i_squared_zero_when_q_le_df(self):
        assert _i_squared(1.0, 3) == 0.0  # Q < df → I²=0

    def test_i_squared_positive(self):
        assert _i_squared(10.0, 3) > 0.0

    def test_tau_squared_non_negative(self):
        variances = [0.1, 0.2, 0.15]
        tau2 = _tau_squared(10.0, 2, variances)
        assert tau2 >= 0.0


# ── Security / input sanitisation ────────────────────────────────────────

class TestSecurity:
    def test_path_traversal_nonexistent(self):
        """Passing a non-existent path raises ForestPlotError, not OSError leak."""
        with pytest.raises(ForestPlotError, match="Cannot read"):
            parse_csv(Path("/nonexistent/../../etc/passwd"))

    def test_formula_injection_in_author(self, tmp_path):
        """CSV formula injection: authors starting with = should be stored as plain text."""
        rows = [{"author": "=cmd|'/c calc'!A1", "year": "2020",
                 "effect": "1.5", "ci_lower": "1.0", "ci_upper": "2.0"}]
        path = _write_csv(rows, tmp_path)
        studies = parse_csv(path)
        # The dangerous string is stored; it's safe because we never execute it.
        # The test confirms it doesn't raise and the value is preserved as a string.
        assert studies[0].author == "=cmd|'/c calc'!A1"

    def test_very_large_n(self, tmp_path):
        """Tool handles large study counts without crash."""
        rows = [
            {"author": f"Author{i}", "year": str(2000 + i % 23),
             "effect": "1.5", "ci_lower": "1.1", "ci_upper": "2.0"}
            for i in range(100)
        ]
        path = _write_csv(rows, tmp_path)
        studies = parse_csv(path)
        assert len(studies) == 100
