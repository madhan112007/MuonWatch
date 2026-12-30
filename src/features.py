"""Phase 3: build histogram pull features per (run, lb)."""
import numpy as np
import pandas as pd


def _bin_edges(cfg: dict):
    phi_edges  = np.linspace(-np.pi, np.pi, cfg["bins"]["phi"] + 1)
    eta_edges  = np.linspace(-cfg["cuts"]["abs_eta"], cfg["cuts"]["abs_eta"],
                             cfg["bins"]["eta"] + 1)
    lo = np.log10(cfg["logpt_range_gev"][0])
    hi = np.log10(cfg["logpt_range_gev"][1])
    logpt_edges = np.linspace(lo, hi, cfg["bins"]["logpt"] + 1)
    return phi_edges, eta_edges, logpt_edges


def _histogram(muons: pd.DataFrame, phi_edges, eta_edges, logpt_edges) -> np.ndarray:
    """Concatenated bin counts [phi | eta | logpt]."""
    phi_counts,   _ = np.histogram(muons["phi"], bins=phi_edges)
    eta_counts,   _ = np.histogram(muons["eta"], bins=eta_edges)
    logpt_counts, _ = np.histogram(
        np.log10(muons["pt"].clip(lower=1e-6)), bins=logpt_edges
    )
    return np.concatenate([phi_counts, eta_counts, logpt_counts]).astype(float)


def build_features(
    events: pd.DataFrame,
    muons: pd.DataFrame,
    cfg: dict,
    reference: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Returns (feature_df, reference).
    feature_df has columns: run, lb, n_events, n_muons, rate_pull, pull_0 … pull_N
    reference maps run -> median fraction array (one entry per bin).
    """
    pt_cut     = cfg["cuts"]["pt_analysis_gev"]   # GeV
    min_muons  = cfg["min_muons_per_block"]

    # Apply analysis-level pt cut (extraction cut was looser)
    muons = muons[muons["pt"] > pt_cut].copy()

    phi_edges, eta_edges, logpt_edges = _bin_edges(cfg)
    n_bins = cfg["bins"]["phi"] + cfg["bins"]["eta"] + cfg["bins"]["logpt"]

    records = []
    for (run, lb), grp in events.groupby(["run", "lb"]):
        block_mu = muons[muons["event_id"].isin(grp["event_id"])]
        n_ev     = len(grp)
        counts   = _histogram(block_mu, phi_edges, eta_edges, logpt_edges)
        records.append({
            "run": run, "lb": lb,
            "n_events": n_ev, "n_muons": len(block_mu),
            "counts": counts,
        })

    before  = len(records)
    records = [r for r in records if r["n_muons"] >= min_muons]
    dropped = before - len(records)
    if dropped:
        print(f"[features] Dropped {dropped} blocks with < {min_muons} muons")

    if not records:
        raise RuntimeError("No blocks remain after minimum-muons filter")

    df = pd.DataFrame(records)

    # Build per-run reference from median bin fractions if not supplied
    if reference is None:
        reference = {}
        for run, grp in df.groupby("run"):
            mat    = np.stack(grp["counts"].values)          # (n_lbs, n_bins)
            totals = mat.sum(axis=1, keepdims=True)
            fracs  = mat / np.where(totals == 0, 1, totals)
            reference[run] = np.median(fracs, axis=0)
            rates  = grp["n_muons"].values / np.maximum(grp["n_events"].values, 1)
            reference[(run, "median_rate")] = float(np.median(rates))

    pull_cols = [f"pull_{i}" for i in range(n_bins)]
    pull_rows  = []
    rate_pulls = []

    for _, row in df.iterrows():
        run    = row["run"]
        counts = row["counts"]
        total  = counts.sum()
        ref    = reference[run]
        exp    = ref * total
        pulls  = (counts - exp) / np.sqrt(exp + 1)
        pull_rows.append(pulls)

        # Rate pull: (observed muon count - expected) / sqrt(expected + 1)
        # expected = run-median muons-per-event * events in this block
        rate_key = (run, "median_rate")
        if rate_key in reference:
            med_rate = reference[rate_key]
        else:
            run_mask = df["run"] == run
            med_rate = (df.loc[run_mask, "n_muons"] /
                        df.loc[run_mask, "n_events"].clip(lower=1)).median()
        expected_count = med_rate * row["n_events"]
        rate_pull = (row["n_muons"] - expected_count) / np.sqrt(expected_count + 1)
        rate_pulls.append(rate_pull)

    pull_df = pd.DataFrame(pull_rows, columns=pull_cols)
    pull_df.insert(0, "rate_pull", rate_pulls)
    result = pd.concat(
        [df[["run", "lb", "n_events", "n_muons"]].reset_index(drop=True), pull_df],
        axis=1,
    )
    return result, reference
