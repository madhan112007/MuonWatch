"""Phase 3: inject simulated detector failures into a muon block."""
import numpy as np
import pandas as pd

PHI_EDGES = np.linspace(-np.pi, np.pi, 17)  # 16 phi sectors


def inject(muons: pd.DataFrame, kind: str, strength: float, seed: int,
           cfg: dict | None = None) -> pd.DataFrame:
    """
    Return a modified copy of muons. The input is never changed.

    kind     : 'dead_sector' | 'hot_spot' | 'momentum_shift'
    strength : drop probability | added fraction | pt multiplier
    cfg      : needed for pt_analysis_gev cut (hot_spot) and abs_eta (momentum_shift)
    """
    rng = np.random.default_rng(seed)
    df  = muons.copy()

    if kind == "dead_sector":
        sector = int(rng.integers(0, 16))
        lo, hi = PHI_EDGES[sector], PHI_EDGES[sector + 1]
        in_sector = (df["phi"] >= lo) & (df["phi"] < hi)
        drop_mask = in_sector & (rng.random(len(df)) < strength)
        df = df[~drop_mask].reset_index(drop=True)

    elif kind == "hot_spot":
        pt_cut = cfg["cuts"]["pt_analysis_gev"] if cfg else 5.0
        pool   = df[df["pt"] > pt_cut]
        if len(pool) == 0:
            return df
        centre    = pool.sample(1, random_state=int(seed)).iloc[0]
        n_fake    = max(1, int(round(len(df) * strength)))
        pt_sample = pool["pt"].sample(n_fake, replace=True,
                                      random_state=int(seed)).values
        # Assign fake muons a real event_id from the block so they survive
        # the event_id join in build_features. A hot spot adds extra hits
        # in existing events, so borrowing real event_ids is correct.
        eid_sample = df["event_id"].sample(n_fake, replace=True,
                                           random_state=int(seed)).values
        fake = pd.DataFrame({
            "event_id": eid_sample,
            "pt":  pt_sample,
            "eta": np.full(n_fake, centre["eta"]),
            "phi": np.full(n_fake, centre["phi"]),
        })
        df = pd.concat([df, fake], ignore_index=True)

    elif kind == "momentum_shift":
        abs_eta = cfg["cuts"]["abs_eta"] if cfg else 2.4
        breaks  = [-abs_eta, -abs_eta / 3, abs_eta / 3, abs_eta]
        region  = int(rng.integers(0, 3))
        lo, hi  = breaks[region], breaks[region + 1]
        mask    = (df["eta"] >= lo) & (df["eta"] < hi)
        df.loc[mask, "pt"] = df.loc[mask, "pt"] * strength
        # analysis pt cut applied later in features.py

    else:
        raise ValueError(f"Unknown injection kind: {kind}")

    return df
