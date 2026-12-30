"""Tests covering spec section 11."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.synthetic import make_data
from src.features import build_features, _bin_edges
from src.inject import inject
from src.detectors import MaxPullDetector, IsolationForestDetector, AutoencoderDetector


@pytest.fixture
def cfg():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture
def data(cfg):
    return make_data(cfg, seed=0)


@pytest.fixture
def one_block(cfg, data):
    """A single clean block with enough muons for all injection tests."""
    events, muons = data
    # pick the first (run, lb) that has >= 100 muons above analysis cut
    pt_cut = cfg["cuts"]["pt_analysis_gev"]
    for (run, lb), grp in events.groupby(["run", "lb"]):
        block_mu = muons[muons["event_id"].isin(grp["event_id"])]
        if (block_mu["pt"] > pt_cut).sum() >= 100:
            return grp.copy(), block_mu.copy()
    pytest.skip("No block with enough muons found in synthetic data")


# 1. Histogram counts equal the number of selected muons in range
def test_histogram_counts(cfg, data):
    events, muons = data
    pt_cut = cfg["cuts"]["pt_analysis_gev"]
    phi_edges, eta_edges, logpt_edges = _bin_edges(cfg)

    for (run, lb), grp in list(events.groupby(["run", "lb"]))[:3]:
        block_mu = muons[muons["event_id"].isin(grp["event_id"])]
        sel = block_mu[block_mu["pt"] > pt_cut]
        in_phi  = (sel["phi"]  >= phi_edges[0])  & (sel["phi"]  < phi_edges[-1])
        in_eta  = (sel["eta"]  >= eta_edges[0])  & (sel["eta"]  < eta_edges[-1])
        log_pt  = np.log10(sel["pt"].clip(lower=1e-6))
        in_logpt = (log_pt >= logpt_edges[0]) & (log_pt < logpt_edges[-1])

        phi_count,  _ = np.histogram(sel["phi"],  bins=phi_edges)
        eta_count,  _ = np.histogram(sel["eta"],  bins=eta_edges)
        logpt_count, _ = np.histogram(log_pt,     bins=logpt_edges)

        assert phi_count.sum()  == in_phi.sum()
        assert eta_count.sum()  == in_eta.sum()
        assert logpt_count.sum() == in_logpt.sum()


# 2. Dead sector at probability 1 leaves that sector empty
def test_dead_sector_probability_1(cfg, one_block):
    _, block_mu = one_block
    result = inject(block_mu, "dead_sector", strength=1.0, seed=42, cfg=cfg)
    rng    = np.random.default_rng(42)
    sector = int(rng.integers(0, 16))
    phi_edges = np.linspace(-np.pi, np.pi, 17)
    lo, hi = phi_edges[sector], phi_edges[sector + 1]
    assert ((result["phi"] >= lo) & (result["phi"] < hi)).sum() == 0


# 3. Injection does not change the input table
def test_injection_does_not_mutate(cfg, one_block):
    _, block_mu = one_block
    original_hash = pd.util.hash_pandas_object(block_mu).sum()
    inject(block_mu, "dead_sector",    strength=0.5,  seed=0, cfg=cfg)
    inject(block_mu, "hot_spot",       strength=0.02, seed=1, cfg=cfg)
    inject(block_mu, "momentum_shift", strength=1.08, seed=2, cfg=cfg)
    assert pd.util.hash_pandas_object(block_mu).sum() == original_hash


# 4. Same seed gives the same results
def test_same_seed_reproducible(cfg):
    e1, m1 = make_data(cfg, seed=7)
    e2, m2 = make_data(cfg, seed=7)
    pd.testing.assert_frame_equal(e1, e2)
    pd.testing.assert_frame_equal(m1, m2)


# 5. Each hot spot strength changes the histograms, stronger changes them more
def test_hot_spot_strength_monotone(cfg, one_block):
    """More fake muons added at higher strength -> larger histogram change."""
    _, block_mu = one_block
    phi_edges, eta_edges, logpt_edges = _bin_edges(cfg)
    pt_cut = cfg["cuts"]["pt_analysis_gev"]

    def hist_l1(mu):
        sel = mu[mu["pt"] > pt_cut]
        phi_c,  _ = np.histogram(sel["phi"],  bins=phi_edges)
        eta_c,  _ = np.histogram(sel["eta"],  bins=eta_edges)
        lpt_c,  _ = np.histogram(np.log10(sel["pt"].clip(lower=1e-6)), bins=logpt_edges)
        return np.concatenate([phi_c, eta_c, lpt_c]).astype(float)

    base = hist_l1(block_mu)
    diffs = []
    for strength in [0.005, 0.02, 0.05]:
        inj = inject(block_mu, "hot_spot", strength=strength, seed=0, cfg=cfg)
        diffs.append(np.sum(np.abs(hist_l1(inj) - base)))

    assert all(d > 0 for d in diffs), f"Some strengths had zero histogram change: {diffs}"
    assert diffs[0] < diffs[1] < diffs[2], f"Not monotone: {diffs}"


# 5b. Hot spot fake muons survive the event_id join inside build_features
def test_hot_spot_survives_join(cfg, one_block):
    """Fake muons must carry a real event_id so build_features does not drop them."""
    grp, block_mu = one_block
    _, reference = build_features(grp, block_mu, cfg)
    n_clean = build_features(grp, block_mu, cfg, reference=reference)[0]["n_muons"].iloc[0]

    counts = []
    for strength in [0.005, 0.02, 0.05]:
        inj_mu = inject(block_mu, "hot_spot", strength=strength, seed=0, cfg=cfg)
        feat_inj, _ = build_features(grp, inj_mu, cfg, reference=reference)
        n_inj = feat_inj["n_muons"].iloc[0]
        assert n_inj > n_clean, (
            f"strength={strength}: n_muons after join ({n_inj}) not > clean ({n_clean}). "
            f"Fake muons were dropped by the event_id join."
        )
        counts.append(n_inj)

    assert counts[0] < counts[1] < counts[2], (
        f"Muon counts not monotone with strength: {counts}"
    )


# 6. A block with an obvious failure scores higher than a clean block (sign check)
def test_detector_sign(cfg, data):
    """Dead sector at 0.95 must score higher than the clean block for all detectors."""
    events, muons = data
    feat, reference = build_features(events, muons, cfg)
    pcols = [c for c in feat.columns if c.startswith("pull_") or c == "rate_pull"]
    X = feat[pcols].values

    dets = {
        "baseline":         MaxPullDetector(),
        "isolation_forest": IsolationForestDetector(cfg, seed=0),
        "autoencoder":      AutoencoderDetector(cfg, seed=0),
    }
    for name, det in dets.items():
        det.fit(X)

    # Pick a block and inject a strong dead sector
    row = feat.iloc[0]
    run, lb = row["run"], row["lb"]
    grp      = events[(events["run"] == run) & (events["lb"] == lb)]
    block_mu = muons[muons["event_id"].isin(grp["event_id"])]
    inj_mu   = inject(block_mu, "dead_sector", strength=0.95, seed=0, cfg=cfg)
    feat_inj, _ = build_features(grp, inj_mu, cfg, reference=reference)

    x_clean = feat.iloc[[0]][pcols].values
    x_inj   = feat_inj[pcols].values

    for name, det in dets.items():
        s_clean = det.score(x_clean)[0]
        s_inj   = det.score(x_inj)[0]
        assert s_inj > s_clean, (
            f"{name}: injected score {s_inj:.4f} not > clean score {s_clean:.4f}"
        )


# 7. event_id is unique across all runs and blocks
def test_event_id_unique(cfg):
    events, muons = make_data(cfg, seed=0)
    assert events["event_id"].nunique() == len(events), \
        "Duplicate event_ids in events table"
    assert muons["event_id"].isin(events["event_id"]).all(), \
        "Muon event_ids not all present in events table"


# 8. extract assigns global entry-number IDs that are unique across chunks
def test_extract_event_id_unique(cfg, tmp_path):
    """Write a small fake ROOT file in two chunks and verify IDs are unique
    and equal to the global entry index (0, 1, 2, …)."""
    import uproot

    # Build a tiny Events tree: 12 entries split across two chunks of 5
    n = 12
    rng = np.random.default_rng(0)
    # Two runs so IDs would collide if we used run_event instead of entry index
    runs = np.array([194000] * 6 + [194001] * 6, dtype=np.int32)
    lbs  = np.ones(n, dtype=np.int32)
    evts = np.arange(n, dtype=np.int64)   # CMS event numbers restart per run
    nmu  = np.array([1, 0, 2, 1, 0, 1, 0, 1, 2, 0, 1, 1], dtype=np.int32)
    # Flat muon arrays
    total_mu = int(nmu.sum())
    mu_pt  = rng.uniform(6.0, 50.0, total_mu).astype(np.float32)
    mu_eta = rng.uniform(-2.0, 2.0, total_mu).astype(np.float32)
    mu_phi = rng.uniform(-3.14, 3.14, total_mu).astype(np.float32)

    root_path = tmp_path / "fake.root"
    import awkward as ak
    with uproot.recreate(root_path) as f:
        f["Events"] = {
            "run":             runs,
            "luminosityBlock": lbs,
            "event":           evts,
            "nMuon":           nmu,
            "Muon_pt":         ak.Array([list(mu_pt[s:s+c])  for s, c in zip(np.concatenate([[0], np.cumsum(nmu)[:-1]]), nmu)]),
            "Muon_eta":        ak.Array([list(mu_eta[s:s+c]) for s, c in zip(np.concatenate([[0], np.cumsum(nmu)[:-1]]), nmu)]),
            "Muon_phi":        ak.Array([list(mu_phi[s:s+c]) for s, c in zip(np.concatenate([[0], np.cumsum(nmu)[:-1]]), nmu)]),
        }

    from src.extract import extract
    out_dir = tmp_path / "out"
    # Use chunk size of 5 so the 12-entry file is read in 3 chunks
    import src.extract as ext_mod
    orig_chunk = ext_mod.CHUNK_SIZE
    ext_mod.CHUNK_SIZE = 5
    try:
        extract(str(root_path), str(out_dir), cfg)
    finally:
        ext_mod.CHUNK_SIZE = orig_chunk

    ev_parts = sorted(out_dir.glob("run*_events.parquet"))
    assert ev_parts, "No events parquet files written"
    events = pd.concat([pd.read_parquet(p) for p in ev_parts], ignore_index=True)
    events = events.sort_values("event_id", key=lambda s: s.astype(int)).reset_index(drop=True)

    assert events["event_id"].nunique() == n, \
        f"Expected {n} unique event_ids, got {events['event_id'].nunique()}"
    assert list(events["event_id"].astype(int)) == list(range(n)), \
        f"event_ids are not 0..{n-1}: {events['event_id'].tolist()}"


# 8. build_features muon count equals selected muons passed in
def test_build_features_muon_count(cfg, one_block):
    grp, block_mu = one_block
    pt_cut = cfg["cuts"]["pt_analysis_gev"]
    expected = int((block_mu["pt"] > pt_cut).sum())
    feat, _ = build_features(grp, block_mu, cfg)
    assert feat["n_muons"].iloc[0] == expected, (
        f"build_features n_muons={feat['n_muons'].iloc[0]} "
        f"!= selected muons passed in={expected}"
    )


# 10. A block with 30% muons removed gets a clearly negative rate pull
def test_rate_pull_negative_on_muon_loss(cfg, one_block):
    """Removing 30% of muons must give a clearly negative rate pull."""
    grp, block_mu = one_block
    # Build reference from this block alone (reference = itself, so pull ~ 0 clean)
    # Use a multi-block run so the reference is meaningful
    events, muons = make_data(cfg, seed=0)
    feat, reference = build_features(events, muons, cfg)

    run, lb = grp["run"].iloc[0], grp["lb"].iloc[0]
    # Verify clean rate pull is near 0
    clean_feat, _ = build_features(grp, block_mu, cfg, reference=reference)
    clean_rate = clean_feat["rate_pull"].iloc[0]

    # Remove 30% of muons
    reduced_mu = block_mu.sample(frac=0.70, random_state=0)
    red_feat, _ = build_features(grp, reduced_mu, cfg, reference=reference)
    red_rate = red_feat["rate_pull"].iloc[0]

    assert red_rate < clean_rate, (
        f"Rate pull did not decrease after removing muons: "
        f"clean={clean_rate:.3f}, reduced={red_rate:.3f}"
    )
    # The pull should be clearly negative (at least -1 sigma)
    assert red_rate < -1.0, (
        f"Rate pull not clearly negative after 30% muon loss: {red_rate:.3f}"
    )
    assert red_rate < -3.0, (
        f"Rate pull not below -3 after 30% muon loss: {red_rate:.3f}"
    )


# 12. evaluate.main runs end-to-end on synthetic data with a merged reference
def test_evaluate_main_synthetic(cfg, tmp_path):
    """evaluate.main must complete without error on synthetic data.
    Exercises the merged full_ref path including injection scoring."""
    import copy
    from src.evaluate import main

    test_cfg = copy.deepcopy(cfg)
    test_cfg["paths"]["results"] = str(tmp_path)
    # Use only seed 0 and a small injection sample to keep the test fast
    test_cfg["seeds"] = [0]
    test_cfg["max_test_blocks"] = 5
    main(test_cfg, synthetic=True)

    # synthetic=True writes into results_dir / "synthetic"
    out = tmp_path / "synthetic"
    assert (out / "metrics.csv").exists()
    assert (out / "false_alarms.csv").exists()
    assert (out / "scores.parquet").exists()

    metrics = pd.read_csv(out / "metrics.csv")
    assert not metrics.empty
    assert set(metrics["failure_type"]) == {"dead_sector", "hot_spot", "momentum_shift"}


# 11. No run appears in two splits
def test_no_run_in_two_splits(cfg, data):
    from src.evaluate import _split_runs
    events, _ = data
    runs = sorted(events["run"].unique().tolist())
    train, thresh, test = _split_runs(runs, cfg)
    assert set(train).isdisjoint(set(thresh))
    assert set(train).isdisjoint(set(test))
    assert set(thresh).isdisjoint(set(test))
