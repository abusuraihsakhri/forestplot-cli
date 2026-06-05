"""
forestplot.cli
~~~~~~~~~~~~~~
CLI entry point for forestplot-cli.

Usage:
    forestplot studies.csv --measure OR --output plot.png
    forestplot studies.csv --measure MD --method fixed --output plot.svg
    forestplot studies.csv --measure RR --no-pooled --title "My Review" --output plot.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click

from forestplot.model import (
    PlotConfig, ForestPlotError, parse_csv, pool_studies,
)
from forestplot.plotter import render


SUPPORTED_FORMATS = {".png", ".svg", ".pdf"}


@click.command(name="forestplot")
@click.argument("csv_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--measure", "-m", default="OR",
              type=click.Choice(["OR", "RR", "MD", "SMD", "HR"], case_sensitive=False),
              help="Effect measure type.", show_default=True)
@click.option("--method", default="random",
              type=click.Choice(["fixed", "random"], case_sensitive=False),
              help="Pooling method for meta-analysis.", show_default=True)
@click.option("--output", "-o", required=True,
              type=click.Path(dir_okay=False, writable=True),
              help="Output file (.png, .svg, or .pdf).")
@click.option("--title", "-t", default="Forest Plot",
              help="Plot title.", show_default=True)
@click.option("--xlabel", default="",
              help="X-axis label (auto-derived from measure if not set).")
@click.option("--no-pooled", "show_pooled", is_flag=True, default=True,
              flag_value=False,
              help="Omit pooled estimate diamond.")
@click.option("--dpi", default=300, type=int,
              help="DPI for PNG/PDF output.", show_default=True)
@click.option("--font-size", default=10.0, type=float,
              help="Base font size.", show_default=True)
@click.option("--width", default=12.0, type=float,
              help="Figure width in inches.", show_default=True)
def cli(
    csv_file: str,
    measure: str,
    method: str,
    output: str,
    title: str,
    xlabel: str,
    show_pooled: bool,
    dpi: int,
    font_size: float,
    width: float,
) -> None:
    """
    Generate a publication-ready forest plot from a CSV file.

    \b
    CSV must have columns: author, year, effect, ci_lower, ci_upper
    Optional columns:      weight, subgroup

    \b
    Example:
      forestplot studies.csv --measure OR --output forest.png

    \b
    CSV example:
      author,year,effect,ci_lower,ci_upper,subgroup
      Smith,2018,1.45,0.98,2.14,RCTs
      Jones,2020,1.82,1.21,2.73,RCTs
      Lee,2019,0.95,0.61,1.47,Cohorts
    """
    output_path = Path(output)
    if output_path.suffix.lower() not in SUPPORTED_FORMATS:
        click.echo(
            f"ERROR: Output must be one of: {', '.join(sorted(SUPPORTED_FORMATS))}. "
            f"Got: '{output_path.suffix}'",
            err=True,
        )
        sys.exit(1)

    # ── Parse CSV ────────────────────────────────────────────────────────
    try:
        studies = parse_csv(Path(csv_file))
    except ForestPlotError as exc:
        click.echo(f"ERROR parsing CSV: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Loaded {len(studies)} studies from '{csv_file}'.")

    # ── Build config ─────────────────────────────────────────────────────
    try:
        config = PlotConfig(
            measure=measure.upper(),
            title=title,
            xlabel=xlabel,
            show_pooled=show_pooled,
            method=method,
            dpi=dpi,
            font_size=font_size,
            figsize=(width, 0.0),
        )
    except ForestPlotError as exc:
        click.echo(f"ERROR in configuration: {exc}", err=True)
        sys.exit(1)

    # ── Pool studies ─────────────────────────────────────────────────────
    pooled = None
    if show_pooled and len(studies) >= 2:
        log_transform = config.log_scale
        try:
            pooled = pool_studies(studies, config, log_transform=log_transform)
            click.echo(
                f"Pooled estimate ({pooled.method}-effects): "
                f"{pooled.estimate:.3f} "
                f"[{pooled.ci_lower:.3f}–{pooled.ci_upper:.3f}], "
                f"I² = {pooled.i_squared:.1f}%"
            )
        except ForestPlotError as exc:
            click.echo(f"WARNING: Could not compute pooled estimate: {exc}", err=True)
            click.echo("Proceeding without pooled estimate.", err=True)

    # ── Render ───────────────────────────────────────────────────────────
    try:
        render(studies, pooled, config, output_path)
        click.echo(f"✓ Forest plot saved to '{output_path}'")
    except Exception as exc:
        click.echo(f"ERROR rendering plot: {exc}", err=True)
        sys.exit(1)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
