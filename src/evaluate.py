"""Phase 4: evaluation pipeline."""
import argparse
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

from src.features import build_features
from src.inject import inject
from src.detectors import MaxPullDetector, IsolationForestDetector, AutoencoderDetector

FAILURE_TYPES = {
    "dead_sector":     [0.3, 0.6, 0.95],
    "hot_spot":        [0.005, 0.02, 0.05],
    "momentum_shift":  [1.03, 1.08, 1.15],
}


def _pull_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("pull_") or c == "rate_pull"]


def _split_runs(runs: list, cfg: dict) -> tuple[list, list, list]:
    s = cfg["split"]
    n = len(runs)
    n_train  = max(1, round(n * s["train"]))
    n_thresh = max(1, round(n * s["threshold"]))
    if n - n_train - n_thresh < 1:
        raise RuntimeError(
            f"Too few runs for split: found {n}, need at least 3"
        )
    return runs[:n_train], runs[n_train:n_train + n_thresh], runs[n_train + n_thresh:]


def _load_real(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev_parts = sorted(pathlib.Path(data_dir).glob("run*_events.parquet"))
    mu_parts = sorted(pathlib.Path(data_dir).glob("run*_muons.parquet"))
    if not ev_parts:
        raise FileNotFoundError(f"No extracted parquet files found in {data_dir}")
    events = pd.concat([pd.read_parquet(p) for p in ev_parts], ignore_index=True)
    muons  = pd.concat([pd.read_parquet(p) for p in mu_parts], ignore_index=True)
    return events, muons


def _detectors(cfg: dict, seed: int) -> dict:
    return {
        "baseline":         MaxPullDetector(),
        "isolation_forest": IsolationForestDetector(cfg, seed=seed),
        "autoencoder":      AutoencoderDetector(cfg, seed=seed),
    }


def main(cfg: dict, synthetic: bool = False) -> None:
    results_dir = pathlib.Path(cfg["paths"]["results"])
    results_dir.mkdir(exist_ok=True)

    if synthetic:
        from src.synthetic import make_data
        events, muons = make_data(cfg, seed=0)
    else:
        events, muons = _load_real(cfg["paths"]["data"])

    runs = sorted(events["run"].unique().tolist())
    if len(runs) < 3:
        raise RuntimeError(f"Too few runs for split: found {len(runs)}, need at least 3")

    # Build features for all runs, then drop runs with too few blocks
    all_ev_mu = {r: (events[events["run"] == r],
                     muons[muons["event_id"].isin(events[events["run"] == r]["event_id"])])
                 for r in runs}
    all_feats = {}
    all_refs  = {}
    for r in runs:
        ev_r, mu_r = all_ev_mu[r]
        try:
            f, ref = build_features(ev_r, mu_r, cfg)
            all_feats[r] = f
            all_refs[r]  = ref
        except RuntimeError:
            pass

    min_blocks = cfg.get("min_blocks_per_run", 0)
    kept_runs = sorted(r for r in all_feats if len(all_feats[r]) >= min_blocks)
    dropped_runs = [r for r in runs if r not in kept_runs]
    if dropped_runs:
        print(f"[evaluate] Dropped {len(dropped_runs)} runs with < {min_blocks} blocks: "
              f"{dropped_runs}")
    if len(kept_runs) < 3:
        raise RuntimeError(
            f"Too few runs after min_blocks_per_run filter: {len(kept_runs)}, need at least 3"
        )

    train_runs, thresh_runs, test_runs = _split_runs(kept_runs, cfg)
    assert not (set(train_runs) & set(thresh_runs) & set(test_runs)), "Run overlap in split"

    train_feat  = pd.concat([all_feats[r] for r in train_runs],  ignore_index=True)
    thresh_feat = pd.concat([all_feats[r] for r in thresh_runs], ignore_index=True)
    test_feat   = pd.concat([all_feats[r] for r in test_runs],   ignore_index=True)
    train_ref   = {r: all_refs[r] for r in train_runs}
    thresh_ref  = {r: all_refs[r] for r in thresh_runs}
    test_ref    = {r: all_refs[r] for r in test_runs}

    def subset(r_list):
        mask = events["run"].isin(r_list)
        ev   = events[mask]
        mu   = muons[muons["event_id"].isin(ev["event_id"])]
        return ev, mu

    _, test_mu   = subset(test_runs)
    test_ev, _   = subset(test_runs)

    # full_ref used when scoring single injected blocks
    full_ref = {**test_ref, **thresh_ref, **train_ref}

    pcols   = _pull_cols(train_feat)
    X_train = train_feat[pcols].values
    X_thresh = thresh_feat[pcols].values
    X_test   = test_feat[pcols].values

    # Optionally cap test blocks for injection loop
    max_tb = cfg.get("max_test_blocks") or len(test_feat)
    test_sample = test_feat.sample(min(max_tb, len(test_feat)),
                                   random_state=0).reset_index(drop=True)

    metrics_rows, fa_rows, score_rows = [], [], []

    for seed in cfg["seeds"]:
        dets = _detectors(cfg, seed)
        for name, det in dets.items():
            det.fit(X_train)
            threshold = np.quantile(det.score(X_thresh), cfg["threshold_quantile"])

            clean_scores = det.score(X_test)
            fa_rate = float((clean_scores > threshold).mean())
            fa_rows.append({"detector": name, "seed": seed, "false_alarm_rate": fa_rate})

            for idx, row in test_feat.iterrows():
                score_rows.append({
                    "run": row["run"], "lb": row["lb"],
                    "detector": name, "seed": seed,
                    "score": float(clean_scores[idx - test_feat.index[0]]),
                    "injected": False,
                })

            for kind, strengths in FAILURE_TYPES.items():
                for strength in strengths:
                    detected = 0
                    total    = 0
                    for _, feat_row in test_sample.iterrows():
                        run, lb = feat_row["run"], feat_row["lb"]
                        grp     = test_ev[(test_ev["run"] == run) & (test_ev["lb"] == lb)]
                        block_mu = test_mu[test_mu["event_id"].isin(grp["event_id"])]
                        if len(block_mu) == 0:
                            continue
                        inj_mu = inject(block_mu, kind, strength, seed=seed, cfg=cfg)
                        try:
                            feat_inj, _ = build_features(grp, inj_mu, cfg,
                                                         reference=full_ref)
                        except RuntimeError:
                            continue
                        if feat_inj.empty:
                            continue
                        s = det.score(feat_inj[pcols].values)[0]
                        score_rows.append({
                            "run": run, "lb": lb,
                            "detector": name, "seed": seed,
                            "score": float(s), "injected": True,
                        })
                        detected += int(s > threshold)
                        total    += 1

                    rate = detected / total if total > 0 else float("nan")
                    metrics_rows.append({
                        "detector": name, "failure_type": kind,
                        "strength": strength, "seed": seed,
                        "detection_rate": rate,
                    })

    metrics_df = pd.DataFrame(metrics_rows)
    fa_df      = pd.DataFrame(fa_rows)
    scores_df  = pd.DataFrame(score_rows)

    metrics_df.to_csv(results_dir / "metrics.csv",   index=False)
    fa_df.to_csv(results_dir / "false_alarms.csv",   index=False)
    scores_df.to_parquet(results_dir / "scores.parquet", index=False)

    _make_plots(metrics_df, scores_df, results_dir)
    print("[evaluate] Done. Results in", results_dir)
    print(metrics_df.groupby(["detector", "failure_type", "strength"])
          ["detection_rate"].mean().to_string())


def _make_plots(metrics_df, scores_df, out):
    for kind in FAILURE_TYPES:
        fig, ax = plt.subplots()
        sub = metrics_df[metrics_df["failure_type"] == kind]
        for det, grp in sub.groupby("detector"):
            agg = grp.groupby("strength")["detection_rate"].agg(["mean", "std"]).reset_index()
            ax.errorbar(agg["strength"], agg["mean"], yerr=agg["std"],
                        label=det, marker="o")
        ax.set_xlabel("Strength")
        ax.set_ylabel("Detection rate")
        ax.set_title(f"Detection rate vs strength: {kind}")
        ax.legend()
        fig.savefig(out / f"detection_{kind}.png", dpi=100)
        plt.close(fig)

    sub = scores_df[
        (scores_df["detector"] == "baseline") &
        (scores_df["seed"] == 0) &
        (~scores_df["injected"])
    ]
    if not sub.empty:
        fig, ax = plt.subplots()
        ax.plot(sub["score"].values)
        ax.set_xlabel("Block index")
        ax.set_ylabel("Score")
        ax.set_title("Baseline score over test blocks")
        fig.savefig(out / "scores_over_blocks.png", dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, synthetic=args.synthetic)
