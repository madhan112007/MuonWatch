"""Phase 4: evaluation pipeline."""
import argparse
import pathlib
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.detectors import AutoencoderDetector, IsolationForestDetector, MaxPullDetector
from src.features import build_features
from src.inject import inject

FAILURE_TYPES = {
    "dead_sector":    [0.3, 0.6, 0.95],
    "hot_spot":       [0.005, 0.02, 0.05],
    "momentum_shift": [1.03, 1.08, 1.15],
}


def _pull_cols(df):
    return [c for c in df.columns if c.startswith("pull_") or c == "rate_pull"]


def _split_runs(runs, cfg):
    s, n = cfg["split"], len(runs)
    n_train = max(1, round(n * s["train"]))
    n_thresh = max(1, round(n * s["threshold"]))
    if n - n_train - n_thresh < 1:
        raise RuntimeError(f"Too few runs for split: found {n}, need at least 3")
    return runs[:n_train], runs[n_train:n_train + n_thresh], runs[n_train + n_thresh:]


def _iter_runs(cfg, synthetic):
    """Yield (run, events, muons), one run at a time."""
    if synthetic:
        from src.synthetic import make_data
        events, muons = make_data(cfg, seed=0)
        for run, ev in events.groupby("run"):
            yield run, ev, muons[muons["event_id"].isin(ev["event_id"])]
        return
    parts = sorted(pathlib.Path(cfg["paths"]["data"]).glob("run*_events.parquet"))
    if not parts:
        raise FileNotFoundError("No extracted parquet files found")
    seen = set()
    for path in parts:
        ev = pd.read_parquet(path)
        mu = pd.read_parquet(path.with_name(path.name.replace("_events", "_muons")))
        runs = ev["run"].unique()
        if len(runs) != 1 or runs[0] in seen:
            raise RuntimeError(f"Expected one file per run, check {path.name}")
        seen.add(runs[0])
        yield int(runs[0]), ev, mu


def _detectors(cfg, seed):
    return {
        "baseline": MaxPullDetector(),
        "isolation_forest": IsolationForestDetector(cfg, seed=seed),
        "autoencoder": AutoencoderDetector(cfg, seed=seed),
    }


def main(cfg, synthetic=False):
    # Synthetic output goes to its own folder so it never overwrites real results
    results_dir = pathlib.Path(cfg["paths"]["results"])
    if synthetic:
        results_dir = results_dir / "synthetic"
    results_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    print("[evaluate] Building features...", flush=True)
    feats, refs = {}, {}
    for run, ev, mu in _iter_runs(cfg, synthetic):
        try:
            feats[run], ref = build_features(ev, mu, cfg)
            refs.update(ref)
        except RuntimeError:
            pass

    min_blocks = cfg.get("min_blocks_per_run", 0)
    kept = sorted(r for r in feats if len(feats[r]) >= min_blocks)
    print(f"[evaluate] Runs kept: {len(kept)}, dropped: {len(feats) - len(kept)}")
    train_runs, thresh_runs, test_runs = _split_runs(kept, cfg)

    train_feat = pd.concat([feats[r] for r in train_runs], ignore_index=True)
    thresh_feat = pd.concat([feats[r] for r in thresh_runs], ignore_index=True)
    test_feat = pd.concat([feats[r] for r in test_runs], ignore_index=True)
    pcols = _pull_cols(train_feat)

    max_tb = cfg.get("max_test_blocks") or len(test_feat)
    sample = test_feat.sample(min(max_tb, len(test_feat)), random_state=0)
    wanted = set(zip(sample["run"], sample["lb"]))

    # Look up each sampled block once
    print(f"[evaluate] Collecting {len(wanted)} test blocks...", flush=True)
    blocks = {}
    for run, ev, mu in _iter_runs(cfg, synthetic):
        lbs = {lb for r, lb in wanted if r == run}
        if not lbs:
            continue
        ev = ev[ev["lb"].isin(lbs)]
        mu = mu[mu["event_id"].isin(ev["event_id"])]
        mu_lb = mu["event_id"].map(ev.set_index("event_id")["lb"])
        mu_groups = dict(tuple(mu.groupby(mu_lb)))
        for lb, grp in ev.groupby("lb"):
            if lb in mu_groups:
                blocks[(run, lb)] = (grp, mu_groups[lb])

    # A damaged copy of a kept block must never be dropped for having few muons
    inj_cfg = {**cfg, "min_muons_per_block": 0}
    metrics_rows, fa_rows, score_rows = [], [], []

    for n_seed, seed in enumerate(cfg["seeds"], 1):
        print(f"[evaluate] Seed {n_seed}/{len(cfg['seeds'])}: training...", flush=True)
        dets, thresholds = _detectors(cfg, seed), {}
        for name, det in dets.items():
            det.fit(train_feat[pcols].values)
            thresholds[name] = np.quantile(det.score(thresh_feat[pcols].values),
                                           cfg["threshold_quantile"])
            clean = det.score(test_feat[pcols].values)
            fa_rows.append({"detector": name, "seed": seed,
                            "false_alarm_rate": float((clean > thresholds[name]).mean())})
            score_rows.append(pd.DataFrame({
                "run": test_feat["run"], "lb": test_feat["lb"], "detector": name,
                "seed": seed, "score": clean, "injected": False}))

        for kind, strengths in FAILURE_TYPES.items():
            for strength in strengths:
                damaged = []
                for grp, block_mu in blocks.values():
                    inj_mu = inject(block_mu, kind, strength, seed=seed, cfg=cfg)
                    damaged.append(build_features(grp, inj_mu, inj_cfg, reference=refs)[0])
                damaged = pd.concat(damaged, ignore_index=True)

                for name, det in dets.items():
                    scores = det.score(damaged[pcols].values)
                    metrics_rows.append({
                        "detector": name, "failure_type": kind,
                        "strength": strength, "seed": seed,
                        "detection_rate": float((scores > thresholds[name]).mean())})
                    score_rows.append(pd.DataFrame({
                        "run": damaged["run"], "lb": damaged["lb"], "detector": name,
                        "seed": seed, "score": scores, "injected": True}))
                print(f"  {kind} {strength}: done "
                      f"({(time.time() - start) / 60:.1f} min elapsed)", flush=True)

    metrics_df = pd.DataFrame(metrics_rows)
    fa_df = pd.DataFrame(fa_rows)
    scores_df = pd.concat(score_rows, ignore_index=True)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    fa_df.to_csv(results_dir / "false_alarms.csv", index=False)
    scores_df.to_parquet(results_dir / "scores.parquet", index=False)
    _make_plots(metrics_df, scores_df, results_dir)

    print("[evaluate] Done. Results in", results_dir)
    print(metrics_df.groupby(["detector", "failure_type", "strength"])
          ["detection_rate"].mean().to_string())
    print("\nFalse alarm rate (mean over seeds):")
    print(fa_df.groupby("detector")["false_alarm_rate"].mean().to_string())


def _make_plots(metrics_df, scores_df, out):
    for kind in FAILURE_TYPES:
        fig, ax = plt.subplots()
        sub = metrics_df[metrics_df["failure_type"] == kind]
        for det, grp in sub.groupby("detector"):
            agg = grp.groupby("strength")["detection_rate"].agg(["mean", "std"]).reset_index()
            ax.errorbar(agg["strength"], agg["mean"], yerr=agg["std"], label=det, marker="o")
        ax.set_xlabel("Strength")
        ax.set_ylabel("Detection rate")
        ax.set_title(f"Detection rate vs strength: {kind}")
        ax.legend()
        fig.savefig(out / f"detection_{kind}.png", dpi=100)
        plt.close(fig)

    sub = scores_df[(scores_df["detector"] == "baseline") &
                    (scores_df["seed"] == 0) & (~scores_df["injected"])]
    fig, ax = plt.subplots()
    ax.plot(sub["score"].values)
    ax.set_xlabel("Block index")
    ax.set_ylabel("Score")
    ax.set_title("Baseline score over test blocks")
    fig.savefig(out / "scores_over_blocks.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, synthetic=args.synthetic)