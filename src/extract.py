"""Phase 2: extract muon and event tables from the CMS NanoAOD file."""
import argparse
import pathlib
import uproot
import awkward as ak
import numpy as np
import pandas as pd
import yaml

COLUMNS = ["run", "luminosityBlock", "event", "nMuon", "Muon_pt", "Muon_eta", "Muon_phi"]
CHUNK_SIZE = 100_000


def extract(path: str, out_dir: str, cfg: dict) -> None:
    src = pathlib.Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pt_cut  = cfg["cuts"]["pt_extract_gev"]   # GeV (NanoAOD pt is already in GeV)
    eta_cut = cfg["cuts"]["abs_eta"]

    # Check columns exist before reading
    with uproot.open(src) as f:
        tree = f["Events"]
        missing = [c for c in COLUMNS if c not in tree.keys()]
        if missing:
            raise RuntimeError(f"Missing columns {missing} in {src}")

    # Accumulate per-run buffers; flush to Parquet when a run changes
    ev_buf:  dict[int, list] = {}
    mu_buf:  dict[int, list] = {}

    with uproot.open(src) as f:
        tree = f["Events"]
        offset = 0  # global entry index across chunks
        for batch in tree.iterate(COLUMNS, step_size=CHUNK_SIZE, library="ak"):
            run_arr = ak.to_numpy(batch["run"])
            lb_arr  = ak.to_numpy(batch["luminosityBlock"])

            pt_jag  = batch["Muon_pt"]
            eta_jag = batch["Muon_eta"]
            phi_jag = batch["Muon_phi"]
            counts  = ak.to_numpy(ak.num(pt_jag))

            pt_flat  = ak.to_numpy(ak.flatten(pt_jag))
            eta_flat = ak.to_numpy(ak.flatten(eta_jag))
            phi_flat = ak.to_numpy(ak.flatten(phi_jag))

            n = len(run_arr)
            # event_id = global entry number in the file (spec §5)
            eid_arr  = np.arange(offset, offset + n).astype(str)
            eid_flat = np.repeat(eid_arr, counts)
            offset  += n

            mask = (pt_flat > pt_cut) & (np.abs(eta_flat) < eta_cut)

            for i, (run, lb, eid) in enumerate(zip(run_arr, lb_arr, eid_arr)):
                run = int(run)
                ev_buf.setdefault(run, []).append({
                    "event_id": eid, "run": run, "lb": int(lb)
                })

            # muons: filter and assign to run via repeated run array
            run_flat = np.repeat(run_arr, counts)
            for run in np.unique(run_flat):
                run = int(run)
                sel = mask & (run_flat == run)
                if sel.any():
                    mu_buf.setdefault(run, []).append(pd.DataFrame({
                        "event_id": eid_flat[sel],
                        "pt":       pt_flat[sel],
                        "eta":      eta_flat[sel],
                        "phi":      phi_flat[sel],
                    }))

    # Write one Parquet file per run
    all_runs = sorted(set(ev_buf) | set(mu_buf))
    for run in all_runs:
        ev_df = pd.DataFrame(ev_buf.get(run, []))
        mu_df = pd.concat(mu_buf.get(run, [pd.DataFrame(
            columns=["event_id", "pt", "eta", "phi"])]), ignore_index=True)
        ev_df.to_parquet(out / f"run{run}_events.parquet", index=False)
        mu_df.to_parquet(out / f"run{run}_muons.parquet",  index=False)
        print(f"[extract] run {run}: {len(ev_df)} events, {len(mu_df)} muons")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    extract(cfg["input_file"], cfg["paths"]["data"], cfg)


if __name__ == "__main__":
    main()
