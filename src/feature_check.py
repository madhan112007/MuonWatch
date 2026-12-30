"""Phase 3 gate check: build features on real data one run at a time and report
pull statistics, block counts, and split sizes. Writes results/feature_check.txt."""
import pathlib
import sys
import numpy as np
import pandas as pd
import yaml

from src.features import build_features
from src.evaluate import _split_runs


def main(config_path: str = "config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data_dir    = pathlib.Path(cfg["paths"]["data"])
    results_dir = pathlib.Path(cfg["paths"]["results"])
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "feature_check.txt"

    n_phi   = cfg["bins"]["phi"]
    n_eta   = cfg["bins"]["eta"]
    n_logpt = cfg["bins"]["logpt"]
    min_blocks = cfg.get("min_blocks_per_run", 0)

    ev_files = sorted(data_dir.glob("run*_events.parquet"))
    if not ev_files:
        sys.exit(f"No events parquet files found in {data_dir}")

    # ── 1. total events ──────────────────────────────────────────────────────
    total_events = 0
    for p in ev_files:
        total_events += len(pd.read_parquet(p, columns=["event_id"]))

    # ── 2-3. per-run feature building ────────────────────────────────────────
    run_summary   = []
    all_feat_rows = []

    for ev_path in ev_files:
        run    = int(ev_path.stem.replace("run", "").replace("_events", ""))
        mu_path = data_dir / f"run{run}_muons.parquet"

        events = pd.read_parquet(ev_path)
        muons  = pd.read_parquet(mu_path)

        n_blocks_before = events.groupby(["run", "lb"]).ngroups

        try:
            feat, _ = build_features(events, muons, cfg)
        except RuntimeError as e:
            run_summary.append({
                "run": run, "blocks_before": n_blocks_before,
                "blocks_kept": 0, "blocks_dropped": n_blocks_before,
                "run_dropped": True, "drop_reason": str(e),
            })
            continue

        n_kept    = len(feat)
        n_dropped = n_blocks_before - n_kept

        # Drop entire run if too few blocks remain after muon filter
        if n_kept < min_blocks:
            run_summary.append({
                "run": run, "blocks_before": n_blocks_before,
                "blocks_kept": n_kept, "blocks_dropped": n_blocks_before,
                "run_dropped": True,
                "drop_reason": f"only {n_kept} blocks after muon filter (< {min_blocks})",
            })
            print(f"  run {run}: DROPPED ({n_kept} blocks < min {min_blocks})", flush=True)
            continue

        run_summary.append({
            "run": run, "blocks_before": n_blocks_before,
            "blocks_kept": n_kept, "blocks_dropped": n_dropped,
            "run_dropped": False,
            "drop_reason": f"< {cfg['min_muons_per_block']} muons" if n_dropped else "",
        })
        all_feat_rows.append(feat)
        print(f"  run {run}: {n_blocks_before} blocks -> {n_kept} kept, {n_dropped} dropped",
              flush=True)

    all_feat = pd.concat(all_feat_rows, ignore_index=True)

    # ── pull column groups ────────────────────────────────────────────────────
    phi_cols   = [f"pull_{i}" for i in range(n_phi)]
    eta_cols   = [f"pull_{i}" for i in range(n_phi, n_phi + n_eta)]
    logpt_cols = [f"pull_{i}" for i in range(n_phi + n_eta, n_phi + n_eta + n_logpt)]
    rate_cols  = ["rate_pull"]

    def pull_stats(df: pd.DataFrame, cols: list[str]) -> dict:
        vals = df[cols].values.ravel().astype(float)
        return {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
            "p99":  float(np.percentile(np.abs(vals), 99)),
        }

    phi_stats   = pull_stats(all_feat, phi_cols)
    eta_stats   = pull_stats(all_feat, eta_cols)
    logpt_stats = pull_stats(all_feat, logpt_cols)
    rate_stats  = pull_stats(all_feat, rate_cols)

    # ── 4. split (only runs that passed the min_blocks filter) ───────────────
    kept_runs = sorted(all_feat["run"].unique().tolist())
    train_runs, thresh_runs, test_runs = _split_runs(kept_runs, cfg)

    def split_block_count(runs):
        return int(all_feat[all_feat["run"].isin(runs)].shape[0])

    # ── write report ──────────────────────────────────────────────────────────
    lines = []
    def w(s=""): lines.append(s)

    w("=" * 70)
    w("FEATURE CHECK  —  MuonWatch Phase 3")
    w("=" * 70)

    w()
    w("1. TOTAL EVENTS IN EVENTS TABLES")
    w(f"   {total_events:,}  (expected 26,084,708)")

    w()
    w("2. RUNS AND BLOCKS KEPT / DROPPED")
    w(f"   {'run':>8}  {'before':>7}  {'kept':>6}  {'dropped':>8}  reason")
    w(f"   {'-'*8}  {'-'*7}  {'-'*6}  {'-'*8}  ------")
    total_before = total_kept = total_dropped = 0
    runs_dropped = blocks_dropped_for_run = 0
    for r in run_summary:
        w(f"   {r['run']:>8}  {r['blocks_before']:>7}  {r['blocks_kept']:>6}"
          f"  {r['blocks_dropped']:>8}  {r['drop_reason']}")
        total_before  += r["blocks_before"]
        total_kept    += r["blocks_kept"] if not r["run_dropped"] else 0
        total_dropped += r["blocks_dropped"]
        if r["run_dropped"]:
            runs_dropped += 1
            blocks_dropped_for_run += r["blocks_before"]
    w(f"   {'TOTAL':>8}  {total_before:>7}  {total_kept:>6}  {total_dropped:>8}")
    w()
    w(f"   Runs dropped (< {min_blocks} blocks): {runs_dropped}"
      f"  ({blocks_dropped_for_run} blocks lost)")
    w(f"   Runs kept for splitting: {len(kept_runs)}")

    w()
    w("3. PULL STATISTICS FOR CLEAN BLOCKS")
    w(f"   {'feature':>12}  {'mean':>8}  {'std':>8}  {'|pull| p99':>10}")
    w(f"   {'-'*12}  {'-'*8}  {'-'*8}  {'-'*10}")
    for label, stats in [("phi",     phi_stats),
                          ("eta",     eta_stats),
                          ("log10pt", logpt_stats),
                          ("rate",    rate_stats)]:
        w(f"   {label:>12}  {stats['mean']:>8.3f}  {stats['std']:>8.3f}  {stats['p99']:>10.3f}")
    w()
    w("   Target: signed mean near 0, std near 1.")

    w()
    w("4. SPLIT")
    w(f"   {'split':>12}  {'runs':>5}  {'blocks':>7}")
    w(f"   {'-'*12}  {'-'*5}  {'-'*7}")
    for label, runs in [("train",     train_runs),
                         ("threshold", thresh_runs),
                         ("test",      test_runs)]:
        w(f"   {label:>12}  {len(runs):>5}  {split_block_count(runs):>7}")
    w(f"   {'total':>12}  {len(kept_runs):>5}  {total_kept:>7}")

    w()
    w("=" * 70)

    report = "\n".join(lines)
    print("\n" + report)
    out_path.write_text(report)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
