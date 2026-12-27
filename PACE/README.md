# Do Balance Patches Really Balance the Game?

**PACE: Patch-induced Adjustment of Competitive Equilibrium**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25681630.svg)](https://doi.org/10.5281/zenodo.25681630)

---

## Overview

Live competitive platforms routinely use frequent, localized balance patches to curb dominant strategies and maintain ecosystem diversity. Taking the two-stage global equilibrium design framework of Guan & Lei (2026) as a theoretical benchmark, this repository provides the data collection pipeline, two-stage formal patch-note parser, panel builder, econometric estimation suite, publication-quality vector figures, and English presentation slides studying *Honor of Kings* over 308 days (`2026-01-09` to `2026-11-12`, 133 heroes across 5 fixed roles and 4 skill tiers; 159,442 hero-day-tier observations and 133 formal-server patch events).

### Research Questions & Main Findings

1. **RQ1 — Micro Direct Causal Effects & Dynamic Trajectories**: Using a stacked event study (truncated at subsequent patches, hero-clustered SEs) and continuous dose-response regressions, **Buffs** show an initial win-rate dip followed by gradual recovery, whereas **Nerfs** trigger an immediate step-down in win rate via lower damage/gold per minute and KDA without rebound. High-tier ban rates exhibit up to 4 weeks of adjustment lag.
2. **RQ2 — Skill-Tier Heterogeneity & Ban Buffering**: Cross-tier difference-in-differences-in-differences (DDD) reveals a **"Balance Rework Paradox"** — patches calibrated as win-rate neutral for top-tier players (`m = 5`, Peak Top-1000) operate as persistent de facto nerfs for mass-market tiers (`m = 1`, All Tiers), reducing both win rates and pick shares. Meanwhile, top-tier pre-match bans absorb part of the pick-rate shock after nerfs.
3. **RQ3 — Within-Role Peer Spillovers & Holistic Macro Balance**: Exploiting the fixed-slot within-role substitution constraint, untreated peers experience asymmetric **"Double Matthew Effect"** spillovers — freed pick share from nerfs concentrates in Top-3 role leaders, while buff gains are siphoned from bottom-tier (Rank 11+) heroes. Consequently, routine weekly patches slightly *reduce* effective hero diversity ($N_{\mathrm{eff}} = 1/\mathrm{HHI}$) at the top tier, whereas large seasonal system overhauls expand diversity at the cost of higher mass-tier win-rate dispersion.

---

## Directory Structure

```text
PACE/
├── README.md
├── CITATION.cff                  # Machine-readable citation metadata (with Zenodo DOI)
├── requirements.txt              # Python dependencies
├── datas/
│   ├── README.md                 # Data schema, missing-date documentation, and parser details
│   ├── crawl_herostats.py        # Daily multi-tier hero statistics collector (polite rate limiting)
│   ├── crawl_patch_notes.py      # Two-stage formal-server patch parser & continuous intensity scorer
│   ├── build_panel.py            # Hero-day panel, stacked event panel, and macro balance index builder
│   └── run_econometrics.py       # Full OLS / Stacked ES / Dose-Response / DDD / Spillover / Macro suite
└── slides/
    ├── BalanceGame_Slides.pdf    # Presentation slides (English)
    ├── make_slide_figures.py     # Generates vector figures from datas/panel/econometric_results.json
    ├── make_data_figures.py      # Generates data pipeline timeline figure (fig0c)
    └── figures/                  # Pre-rendered publication-quality vector PDF figures
```

> **Note on Data Availability**: To respect third-party terms of service and copyright, **no scraped raw datasets or derived panel files are redistributed in this repository**. All empirical pipelines and pre-rendered vector figures are provided so interested readers can audit every step of the data construction and econometric specification, or re-run the pipeline locally.

---

## Reproduction Guide

### 1. Environment Setup

Run all commands below from inside the `PACE/` directory (tested with Python 3.9+):

```bash
cd PACE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Acquisition & Panel Construction

> Please crawl responsibly and respect source websites. Default settings use low concurrency (`--workers 2`) and a polite delay (`--delay 0.3`). Note that third-party endpoints may enforce rolling historical date windows or change availability over time.

```bash
# Step 1: Collect daily multi-tier hero statistics (modes: 1=All, 3=1350+, 4=Top Ranked, 5=Peak Top-1000)
python3 datas/crawl_herostats.py \
  --start 2026-01-09 --end 2026-11-12 \
  --modes 5 1 3 4 --outdir datas --workers 2 --delay 0.3

# Step 2: Collect and parse formal-server 5v5 balance patch notices (two-stage pipeline)
python3 datas/crawl_patch_notes.py \
  --start 2026-01-09 --end 2026-11-12 \
  --outdir datas --force

# Step 3: Build hero-day panel, stacked event panel, and macro balance indices
python3 datas/build_panel.py --datadir datas --outdir datas/panel
```

### 3. Econometric Estimation & Figure Generation

```bash
# Step 4: Run all econometric specifications (outputs datas/panel/econometric_results.{json,txt})
python3 datas/run_econometrics.py

# Step 5: Regenerate vector PDF figures in slides/figures/
python3 slides/make_slide_figures.py
python3 slides/make_data_figures.py
```

Detailed variable definitions, known source-side missing dates (`2026-05-01` to `2026-05-06` for modes 1/3/4), and parser validation diagnostics are documented in [`datas/README.md`](datas/README.md).

---

## Data Attribution & Disclaimer

- **Daily hero match statistics** are queried from the public aggregation website [`pvp.mcxssg.net/heroes`](https://pvp.mcxssg.net/heroes), which aggregates publicly observable match statistics. All rights to the underlying data belong to their respective owners.
- **Official patch announcements** are queried from Tencent's public *Honor of Kings* announcement feed (`pvp.qq.com`). *Honor of Kings* and all related names/assets are trademarks of Tencent.
- This repository is solely for **academic research and methodological transparency**. It is not affiliated with, endorsed by, or sponsored by Tencent or `pvp.mcxssg.net`.

---

## License

- **Code** (`datas/*.py`, `slides/*.py`): licensed under the [MIT License](../LICENSE-MIT).
- **Documentation, slides, and original figures** (`README.md`, `datas/README.md`, `slides/BalanceGame_Slides.pdf`, `slides/figures/*.pdf`): licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](../LICENSE-CC-BY-4.0).
- **Third-party content**: Any referenced third-party website screenshots, trademarks, or externally fetched game statistics/patch texts remain the property of their respective copyright holders and are excluded from the above open licenses.

---

## Citation

If you use the code, two-stage patch parser, or empirical methodology from this project, please cite the Zenodo archival release ([`10.5281/zenodo.25681630`](https://doi.org/10.5281/zenodo.25681630)) or [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{hao2hang2026pace,
  author       = {HAO2HANG},
  title        = {PACE: Patch-induced Adjustment of Competitive Equilibrium — Replication Code and Presentation Slides},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25681630},
  url          = {https://doi.org/10.5281/zenodo.25681630},
  howpublished = {\url{https://github.com/HAO2HANG/SINE/tree/main/PACE}}
}
```
