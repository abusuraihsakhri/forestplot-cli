# 🌲 forestplot-cli

> Generate publication-ready forest plots from a CSV file — no R, no RevMan, no SPSS.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Most researchers need R or RevMan to produce forest plots. **forestplot-cli** takes a simple CSV of study results and outputs a clean, journal-ready forest plot in PNG, SVG, or PDF — with pooled estimate, I², and heterogeneity statistics computed automatically.

---

## Features

- ✅ **Supports OR, RR, MD, SMD, HR** — log scale auto-applied for ratio measures
- 📊 **Random- or fixed-effects pooling** — DerSimonian-Laird and inverse-variance
- 📐 **Heterogeneity statistics** — I², τ², Cochran's Q, p-value
- 🎨 **Publication-quality output** — PNG, SVG, PDF at 300 DPI
- 🏷️ **Subgroup support** — label studies by subgroup
- ✅ **Input validation** — catches CI inversions, non-positive OR/RR values, bad data
- 🔒 **Path traversal safe** — file read errors wrapped in typed exceptions

---

## Installation

```bash
pip install forestplot-cli
```

From source:
```bash
git clone https://github.com/your-username/forestplot-cli
cd forestplot-cli
pip install -e .
```

**Requirements:** Python 3.10+ | `click` | `matplotlib`

---

## Quick Start

```bash
forestplot studies.csv --measure OR --output forest.png
```

### With options

```bash
forestplot studies.csv \
  --measure OR \
  --method random \
  --title "Effect of Treatment X on Outcome Y" \
  --output forest.pdf
```

---

## CSV Format

Required columns: `author`, `year`, `effect`, `ci_lower`, `ci_upper`

Optional columns: `weight`, `subgroup`

```csv
author,year,effect,ci_lower,ci_upper,subgroup
Smith,2018,1.45,0.98,2.14,RCTs
Jones,2020,1.82,1.21,2.73,RCTs
Lee,2019,0.95,0.61,1.47,Cohorts
Chen,2022,1.23,0.87,1.74,Cohorts
```

Column aliases accepted: `es` → `effect`, `ci_lo` → `ci_lower`, `ci_hi` → `ci_upper`, `yr` → `year`

---

## Options Reference

| Flag | Short | Description | Default |
|------|-------|-------------|---------|
| `--measure` | `-m` | OR, RR, MD, SMD, HR | OR |
| `--method` | | `fixed` or `random` | random |
| `--output` | `-o` | Output file (.png, .svg, .pdf) | required |
| `--title` | `-t` | Plot title | Forest Plot |
| `--xlabel` | | X-axis label (auto-derived if blank) | |
| `--no-pooled` | | Omit pooled diamond | off |
| `--dpi` | | DPI for raster output | 300 |
| `--font-size` | | Base font size | 10.0 |
| `--width` | | Figure width in inches | 12.0 |

---

## Supported Effect Measures

| Measure | Full Name | Null Value | Scale |
|---------|-----------|------------|-------|
| OR | Odds Ratio | 1.0 | Log |
| RR | Risk Ratio | 1.0 | Log |
| HR | Hazard Ratio | 1.0 | Log |
| MD | Mean Difference | 0.0 | Linear |
| SMD | Standardised Mean Difference | 0.0 | Linear |

---

## Project Structure

```
forestplot-cli/
├── forestplot/
│   ├── __init__.py
│   ├── cli.py          # Click CLI entry point
│   ├── model.py        # Data model, CSV parsing, pooling statistics
│   └── plotter.py      # Matplotlib rendering
├── tests/
│   └── test_forestplot.py
├── example_studies.csv
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
pip install pytest
pytest tests/
```

---

## License

MIT — see [LICENSE](LICENSE)

---

*Built by [Abu Suraih](https://github.com/your-username) · Part of the MedStats open-source toolkit*


Developed by Dr. Abu Suraih Sakhri
