"""Synthetic data generator for pipeline testing (Phase 1)."""
import numpy as np
import pandas as pd


def make_data(cfg: dict, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, muons) DataFrames in the same format as extract.py.

    pt is in GeV (matching CMS NanoAOD). Poisson(800) events/block so blocks
    reliably exceed min_muons_per_block after the analysis cut.
    """
    rng = np.random.default_rng(seed)

    n_runs = 8
    n_lbs  = 50
    # pt above the analysis cut so muons survive features.py
    pt_lo  = cfg["cuts"]["pt_analysis_gev"]   # GeV
    eta_cut = cfg["cuts"]["abs_eta"]

    event_rows = []
    muon_rows  = []
    event_counter = 0

    for run_idx in range(n_runs):
        run = 194000 + run_idx * 1000
        for lb in range(1, n_lbs + 1):
            n_events = int(rng.poisson(800))
            for _ in range(n_events):
                eid = f"{run}_{event_counter}"
                event_rows.append({"event_id": eid, "run": run, "lb": lb})
                n_muons = int(rng.poisson(2.0))
                for _ in range(n_muons):
                    # exponential spectrum starting at pt_lo
                    pt  = float(rng.exponential(10.0) + pt_lo)
                    eta = float(rng.uniform(-eta_cut, eta_cut))
                    phi = float(rng.uniform(-np.pi, np.pi))
                    muon_rows.append({"event_id": eid, "pt": pt, "eta": eta, "phi": phi})
                event_counter += 1

    events = pd.DataFrame(event_rows, columns=["event_id", "run", "lb"])
    muons  = pd.DataFrame(muon_rows,  columns=["event_id", "pt", "eta", "phi"])
    return events, muons
