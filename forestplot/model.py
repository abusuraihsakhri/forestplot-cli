"""
forestplot.model
~~~~~~~~~~~~~~~~
Data model, CSV parsing, and pooled-estimate statistics for forest plots.

Supports effect measures: OR, RR, MD, SMD, HR.
Pooled estimate uses inverse-variance fixed-effects and DerSimonian-Laird random-effects.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


VALID_MEASURES = {"OR", "RR", "MD", "SMD", "HR"}


class ForestPlotError(ValueError):
    """Raised for invalid inputs or computation failures."""
    pass


@dataclass
class Study:
    """One row in the forest plot."""
    author: str
    year: int
    effect: float          # point estimate (on natural scale for OR/RR/HR, or MD/SMD)
    ci_lower: float        # 95% CI lower bound
    ci_upper: float        # 95% CI upper bound
    weight: Optional[float] = None   # optional user-supplied weight (%)
    subgroup: str = ""               # optional subgroup label

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        errors: list[str] = []
        if not self.author.strip():
            errors.append("Author cannot be empty.")
        if self.year < 1900 or self.year > 2100:
            errors.append(f"Year {self.year} is out of plausible range (1900–2100).")
        if self.ci_lower >= self.ci_upper:
            errors.append(
                f"CI lower ({self.ci_lower}) must be less than CI upper ({self.ci_upper}) "
                f"for study '{self.author} {self.year}'."
            )
        if not (self.ci_lower <= self.effect <= self.ci_upper):
            errors.append(
                f"Effect estimate ({self.effect}) must lie within CI "
                f"[{self.ci_lower}, {self.ci_upper}] "
                f"for study '{self.author} {self.year}'."
            )
        if self.weight is not None and self.weight < 0:
            errors.append(f"Weight cannot be negative for study '{self.author} {self.year}'.")
        if errors:
            raise ForestPlotError("\n".join(errors))

    @property
    def label(self) -> str:
        return f"{self.author} {self.year}"

    @property
    def se(self) -> float:
        """Standard error estimated from 95% CI width."""
        # CI = estimate ± 1.96 × SE
        return (self.ci_upper - self.ci_lower) / (2 * 1.96)

    @property
    def variance(self) -> float:
        return self.se ** 2

    @property
    def log_effect(self) -> float:
        """Log-transformed effect (for OR, RR, HR). For MD/SMD returns effect as-is."""
        return self.effect   # caller decides log-transform based on measure

    @property
    def ci_width(self) -> float:
        return self.ci_upper - self.ci_lower


@dataclass
class PooledResult:
    """Result of pooling studies using inverse-variance weighting."""
    estimate: float
    ci_lower: float
    ci_upper: float
    i_squared: float         # heterogeneity I² (%)
    tau_squared: float       # between-study variance τ²
    q_stat: float            # Cochran's Q
    q_df: int                # Q degrees of freedom
    q_p_value: float         # p-value for Q
    method: str              # "Fixed" or "Random"
    weights: list[float]     # per-study weights (%)


@dataclass
class PlotConfig:
    """Visual and output configuration for the forest plot."""
    measure: str = "OR"
    title: str = "Forest Plot"
    xlabel: str = ""          # auto-derived if empty
    null_value: float = 1.0   # 1.0 for OR/RR/HR, 0.0 for MD/SMD
    log_scale: bool = False    # auto-set from measure
    show_pooled: bool = True
    method: str = "random"     # "fixed" or "random"
    color_diamond: str = "#c0392b"
    color_study: str = "#2471a3"
    figsize: tuple[float, float] = (12.0, 0.0)   # height auto-computed
    dpi: int = 300
    font_size: float = 10.0

    def __post_init__(self) -> None:
        measure = self.measure.upper()
        if measure not in VALID_MEASURES:
            raise ForestPlotError(
                f"Invalid measure '{self.measure}'. Choose from: {', '.join(sorted(VALID_MEASURES))}"
            )
        self.measure = measure
        # auto-set null value and log scale
        if self.measure in ("OR", "RR", "HR"):
            self.null_value = 1.0
            self.log_scale = True
        else:
            self.null_value = 0.0
            self.log_scale = False
        # auto xlabel
        if not self.xlabel:
            labels = {
                "OR": "Odds Ratio (OR)",
                "RR": "Risk Ratio (RR)",
                "HR": "Hazard Ratio (HR)",
                "MD": "Mean Difference (MD)",
                "SMD": "Standardised Mean Difference (SMD)",
            }
            self.xlabel = labels[self.measure]
        # method normalise
        if self.method.lower() not in ("fixed", "random"):
            raise ForestPlotError("method must be 'fixed' or 'random'.")
        self.method = self.method.lower()


# ── CSV Parsing ──────────────────────────────────────────────────────────

REQUIRED_COLS = {"author", "year", "effect", "ci_lower", "ci_upper"}
OPTIONAL_COLS = {"weight", "subgroup"}


def _normalise_header(col: str) -> str:
    """Lowercase, strip whitespace, normalise common aliases."""
    c = col.strip().lower()
    aliases = {
        "ci lower": "ci_lower", "ci_lo": "ci_lower", "lower": "ci_lower",
        "ci upper": "ci_upper", "ci_hi": "ci_upper", "upper": "ci_upper",
        "es": "effect", "effect_size": "effect", "estimate": "effect",
        "yr": "year",
    }
    return aliases.get(c, c.replace(" ", "_"))


def parse_csv(path: Path) -> list[Study]:
    """
    Parse a CSV file into a list of Study objects.

    Required columns: author, year, effect, ci_lower, ci_upper
    Optional columns: weight, subgroup

    Raises ForestPlotError with row-level detail on any parse failure.
    """
    try:
        raw = path.read_text(encoding="utf-8-sig")  # handle BOM
    except OSError as e:
        raise ForestPlotError(f"Cannot read file '{path}': {e}") from e

    reader = csv.DictReader(io.StringIO(raw))
    if reader.fieldnames is None:
        raise ForestPlotError("CSV file appears to be empty.")

    # normalise column names
    col_map: dict[str, str] = {
        f: _normalise_header(f) for f in reader.fieldnames
    }
    normalised_cols = set(col_map.values())
    missing = REQUIRED_COLS - normalised_cols
    if missing:
        raise ForestPlotError(
            f"CSV is missing required columns: {', '.join(sorted(missing))}.\n"
            f"Found columns: {', '.join(reader.fieldnames)}"
        )

    unknown = normalised_cols - REQUIRED_COLS - OPTIONAL_COLS
    if unknown:
        # Non-fatal: just warn via a comment in the error; don't raise
        pass

    studies: list[Study] = []
    for row_num, raw_row in enumerate(reader, start=2):
        row = {col_map[k]: v for k, v in raw_row.items() if k in col_map}

        def _get_float(field_name: str, row_n: int, row: dict) -> float:
            raw_val = row.get(field_name, "").strip()
            if not raw_val:
                raise ForestPlotError(
                    f"Row {row_n}: '{field_name}' is empty."
                )
            try:
                return float(raw_val)
            except ValueError:
                raise ForestPlotError(
                    f"Row {row_n}: '{field_name}' = {raw_val!r} is not a number."
                )

        def _get_int(field_name: str, row_n: int, row: dict) -> int:
            raw_val = row.get(field_name, "").strip()
            try:
                return int(float(raw_val))
            except (ValueError, TypeError):
                raise ForestPlotError(
                    f"Row {row_n}: '{field_name}' = {raw_val!r} is not a valid year."
                )

        try:
            author = row.get("author", "").strip()
            year   = _get_int("year", row_num, row)
            effect = _get_float("effect", row_num, row)
            ci_lo  = _get_float("ci_lower", row_num, row)
            ci_hi  = _get_float("ci_upper", row_num, row)
            weight_raw = row.get("weight", "").strip()
            weight = float(weight_raw) if weight_raw else None
            subgroup = row.get("subgroup", "").strip()

            studies.append(Study(
                author=author, year=year,
                effect=effect, ci_lower=ci_lo, ci_upper=ci_hi,
                weight=weight, subgroup=subgroup,
            ))
        except ForestPlotError:
            raise
        except Exception as exc:
            raise ForestPlotError(f"Row {row_num}: Unexpected error: {exc}") from exc

    if not studies:
        raise ForestPlotError("CSV contains no data rows.")

    return studies


# ── Pooling statistics ───────────────────────────────────────────────────

def _pool_fixed(effects: list[float], variances: list[float]) -> tuple[float, float, float]:
    """Inverse-variance fixed-effects pooling. Returns (estimate, ci_lo, ci_hi)."""
    weights = [1.0 / v for v in variances]
    w_sum = sum(weights)
    est = sum(w * e for w, e in zip(weights, effects)) / w_sum
    se = math.sqrt(1.0 / w_sum)
    return est, est - 1.96 * se, est + 1.96 * se


def _cochran_q(effects: list[float], variances: list[float]) -> tuple[float, int, float]:
    """Cochran's Q statistic, df, and p-value."""
    import statistics
    weights = [1.0 / v for v in variances]
    w_sum = sum(weights)
    est_fixed = sum(w * e for w, e in zip(weights, effects)) / w_sum
    q = sum(w * (e - est_fixed) ** 2 for w, e in zip(weights, effects))
    df = len(effects) - 1

    # p-value via chi-squared CDF approximation (Wilson-Hilferty)
    if df <= 0:
        p_val = 1.0
    else:
        # Use a simple but accurate chi-squared survival function approximation
        try:
            from math import lgamma, exp, log
            # Regularised incomplete gamma via series expansion (upper tail)
            def chi2_sf(x: float, k: int) -> float:
                """P(chi2 > x) for integer df k using recursion."""
                if x <= 0:
                    return 1.0
                # For k=1
                if k == 1:
                    from math import erfc, sqrt
                    return erfc(sqrt(x / 2))
                # Recursive: P(chi2_k > x) = P(chi2_{k-2} > x) + 2*pdf(x,k)
                # Use log-sum for numerical stability via scipy if available
                try:
                    from scipy.stats import chi2  # type: ignore
                    return float(chi2.sf(x, k))
                except ImportError:
                    # Fallback: rough approximation via normal
                    z = ((x / k) ** (1/3) - (1 - 2/(9*k))) / math.sqrt(2/(9*k))
                    from math import erfc, sqrt
                    return 0.5 * math.erfc(z / math.sqrt(2))
            p_val = chi2_sf(q, df)
        except Exception:
            p_val = float("nan")

    return q, df, p_val


def _i_squared(q: float, df: int) -> float:
    """I² heterogeneity statistic (%)."""
    if df <= 0:
        return 0.0
    return max(0.0, (q - df) / q * 100) if q > 0 else 0.0


def _tau_squared(q: float, df: int, variances: list[float]) -> float:
    """DerSimonian-Laird τ² estimate."""
    weights = [1.0 / v for v in variances]
    w_sum = sum(weights)
    w2_sum = sum(w ** 2 for w in weights)
    c = w_sum - w2_sum / w_sum
    return max(0.0, (q - df) / c) if c > 0 else 0.0


def pool_studies(
    studies: list[Study],
    config: PlotConfig,
    log_transform: bool = False,
) -> PooledResult:
    """
    Pool study estimates using fixed or random-effects inverse-variance weighting.

    For OR/RR/HR: estimates are log-transformed before pooling, then back-transformed.
    For MD/SMD: no transformation.
    """
    if len(studies) < 2:
        raise ForestPlotError("Need at least 2 studies to pool estimates.")

    if log_transform:
        # Safety: reject non-positive values before log
        for s in studies:
            if s.effect <= 0 or s.ci_lower <= 0 or s.ci_upper <= 0:
                raise ForestPlotError(
                    f"Study '{s.label}': effect and CI values must be > 0 for log-scale measures "
                    f"(OR, RR, HR). Got effect={s.effect}, CI=[{s.ci_lower}, {s.ci_upper}]."
                )
        log_effects = [math.log(s.effect) for s in studies]
        # SE on log scale from log CI bounds
        log_vars = [
            ((math.log(s.ci_upper) - math.log(s.ci_lower)) / (2 * 1.96)) ** 2
            for s in studies
        ]
    else:
        log_effects = [s.effect for s in studies]
        log_vars = [s.variance for s in studies]

    q, df, q_p = _cochran_q(log_effects, log_vars)
    i2 = _i_squared(q, df)
    tau2 = _tau_squared(q, df, log_vars)

    if config.method == "random":
        re_vars = [v + tau2 for v in log_vars]
        est_log, ci_lo_log, ci_hi_log = _pool_fixed(log_effects, re_vars)
        method_label = "Random"
        raw_weights = [1.0 / v for v in re_vars]
    else:
        est_log, ci_lo_log, ci_hi_log = _pool_fixed(log_effects, log_vars)
        method_label = "Fixed"
        raw_weights = [1.0 / v for v in log_vars]

    # Compute percentage weights
    w_total = sum(raw_weights)
    pct_weights = [w / w_total * 100 for w in raw_weights]

    if log_transform:
        est    = math.exp(est_log)
        ci_lo  = math.exp(ci_lo_log)
        ci_hi  = math.exp(ci_hi_log)
        tau2_nat = tau2   # report on log scale
    else:
        est, ci_lo, ci_hi = est_log, ci_lo_log, ci_hi_log
        tau2_nat = tau2

    return PooledResult(
        estimate=est, ci_lower=ci_lo, ci_upper=ci_hi,
        i_squared=i2, tau_squared=tau2_nat,
        q_stat=q, q_df=df, q_p_value=q_p,
        method=method_label,
        weights=pct_weights,
    )
