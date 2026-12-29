"""Phase 0: check runs, blocks and muon counts in the CMS 2012B muon data."""
import sys
from collections import Counter

import awkward as ak
import numpy as np
import uproot

BRANCHES = ["run", "luminosityBlock", "Muon_pt", "Muon_eta"]
PT_CUTS = [3, 5, 10, 15]  # GeV


def main(path):
    events, muons = Counter(), Counter()
    passing = Counter()
    total_muons = 0

    for data in uproot.iterate(f"{path}:Events", BRANCHES, step_size=500_000):
        key = ak.to_numpy(data["run"]).astype(np.int64) * 1_000_000 + ak.to_numpy(data["luminosityBlock"])
        in_eta = abs(data["Muon_eta"]) < 2.4
        pt = data["Muon_pt"][in_eta]
        n = ak.to_numpy(ak.sum(pt > 5, axis=1))

        blocks, index = np.unique(key, return_inverse=True)
        for block, e, m in zip(blocks, np.bincount(index), np.bincount(index, weights=n)):
            events[int(block)] += int(e)
            muons[int(block)] += int(m)

        total_muons += int(ak.sum(ak.num(pt)))
        for cut in PT_CUTS:
            passing[cut] += int(ak.sum(pt > cut))
        print(f"  read {sum(events.values()):,} events", end="\r", flush=True)

    per_block = np.array(list(muons.values()))
    runs = Counter(block // 1_000_000 for block in events)
    print(f"\nevents: {sum(events.values()):,}")
    print(f"runs: {len(runs)}, blocks: {len(events)}")
    print(f"runs with 200+ blocks: {sum(v >= 200 for v in runs.values())}")
    print(f"muons (pt > 5) per block: 10th pct {np.percentile(per_block, 10):.0f}, "
          f"median {np.median(per_block):.0f}, max {per_block.max()}")
    for cut in PT_CUTS:
        print(f"muons with pt > {cut} GeV: {100 * passing[cut] / total_muons:.0f}%")


if __name__ == "__main__":
    main(sys.argv[1])
