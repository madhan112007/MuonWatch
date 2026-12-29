# MuonWatch

Anomaly detection for data-quality monitoring on CMS Open Data.

## Question

At a 1% false alarm rate, does an Isolation Forest or a small autoencoder catch more simulated detector failures than a simple threshold on muon data?

## Data and citation

CMS Open Data record 12365 — Run2012B DoubleMuParked, reduced NanoAOD, one file (~3 GiB).
Events were selected by a dimuon trigger; the sample is not unbiased with respect to muon multiplicity.
The source uses validated runs only; no additional good-run-list filtering is applied here.

This project applies the within-run reference idea from:
> Renjie Wang, "Data-quality monitoring of luminosity blocks with ATLAS Open Data", arXiv:2611.07819.
The idea is not original to this project.

## Method

1. Extract muon and event tables per luminosity block (lb) from the local ROOT file.
2. Build histogram features (phi, eta, log10 pt) and compute pulls against the run median.
3. Inject simulated failures (dead sector, hot spot, momentum shift) into test blocks.
4. Score each block with three detectors: max-pull baseline, Isolation Forest, autoencoder (MLPRegressor).
5. Threshold at the 99th percentile of clean scores; evaluate detection rate and false alarm rate.

## How to run

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# Phase 0 – explore the file
python -m src.explore data/raw/Run2012B_DoubleMuParked.root

# Phase 1 – end-to-end on synthetic data
pytest tests/
python -m src.evaluate --synthetic

# Phase 2 – extract real data
python -m src.extract --config config.yaml

# Phase 4 – detectors and evaluation
python -m src.evaluate --config config.yaml
```

## Results

*(filled in after phase 4)*

## Plots

*(filled in after phase 4)*

## Limitations

- Failures are simulated, not real detector faults.
- Muons only; other physics objects are not used.
- One data-taking period (Run2012B); results may not generalise.
- Events are trigger-selected (dimuon trigger), not a minimum-bias sample.
- Reference is computed after the run, not live.
- No filtering with extra quality labels beyond the validated-runs selection in the source.
