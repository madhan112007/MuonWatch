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

All numbers are means over 5 seeds. Threshold = 99th percentile of clean scores on the threshold split (~1% nominal false alarm rate). 500 test blocks sampled per failure type and strength.

### Detection rate

| Failure type | Strength | Baseline | Autoencoder | Isolation Forest |
|---|---|---|---|---|
| dead_sector | 0.30 | 0.020 | 0.030 | 0.022 |
| dead_sector | 0.60 | 0.518 | 0.247 | 0.041 |
| dead_sector | 0.95 | **1.000** | 0.806 | 0.073 |
| hot_spot | 0.005 | 0.009 | 0.018 | 0.013 |
| hot_spot | 0.020 | 0.278 | 0.194 | 0.061 |
| hot_spot | 0.050 | **0.991** | 0.952 | 0.203 |
| momentum_shift | 1.03 | 0.005 | 0.018 | 0.009 |
| momentum_shift | 1.08 | 0.006 | 0.024 | 0.013 |
| momentum_shift | 1.15 | 0.018 | 0.057 | 0.038 |

### False alarm rate (mean over seeds)

| Detector | False alarm rate |
|---|---|
| Baseline | 0.0103 |
| Autoencoder | 0.0111 |
| Isolation Forest | 0.0070 |

**Answer:** At about a 1% false alarm rate, neither machine learning method beat the simple max-pull baseline on medium or strong dead sectors and hot spots. The autoencoder came close on 5% hot spots (95% vs 99%). The Isolation Forest was far behind on the stronger versions of both. No method reliably detected momentum shifts: the autoencoder was highest, at only 6% for a 1.15× shift. Rates near 1% are no better than false alarms.

False alarm rates are close to the 1% nominal level (0.70%–1.11%), consistent with the threshold calibration.

The baseline likely does well on dead sectors and hot spots because both failures concentrate signal in a small number of bins (one phi sector for dead sectors; one phi bin and one eta bin for hot spots, since the features are 1D marginal histograms with no 2D histogram), making the max-pull score sensitive. The Isolation Forest likely underperforms because the pull vectors for these localised failures are sparse and the training set is large relative to the number of trees. These are plausible explanations, not proven causes.

## Plots

Detection rate vs strength: ![dead sector](results/detection_dead_sector.png), ![hot spot](results/detection_hot_spot.png), ![momentum shift](results/detection_momentum_shift.png).

Baseline score over test blocks: ![scores_over_blocks.png](results/scores_over_blocks.png).

## Limitations

- Failures are simulated, not real detector faults.
- Muons only; other physics objects are not used.
- One data-taking period (Run2012B); results may not generalise.
- Events are trigger-selected (dimuon trigger), not a minimum-bias sample.
- Reference is computed after the run, not live.
- Detection rates are estimated from 500 randomly sampled test blocks per failure type and strength, not all test blocks.
- Runs with fewer than 20 blocks after the muon-count filter are excluded from the split.
- No filtering with extra quality labels beyond the validated-runs selection in the source.
