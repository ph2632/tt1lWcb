"""Test only: space and precision if the 256 hidden features of GloParT v3 are stored in the Nano.
    python3 size_hidden.py <nano.root with FatJet_gpt3hid_*> [more files]      (in the CMSSW_15_0_2 environment, next to A_run3.py and the .npz)
Only the AK8 jets with pT > 170 GeV of events with at least one of them, as in the skim."""
import os
import sys
import awkward as ak
import numpy as np
import uproot
import A_run3 as r

layer = np.load(r.LAYER)
names = ["FatJet_gpt3hid_%03d" % i for i in range(r.NHID)]
counts, blocks = [], []
for path in sys.argv[1:]:
    tree = uproot.open(path)["Events"]
    good = tree["FatJet_pt"].array() > 170
    some = ak.any(good, axis=1)
    counts.append(ak.to_numpy(ak.sum(good, axis=1))[some])
    blocks.append(np.stack([ak.to_numpy(ak.flatten(tree[b].array()[good])) for b in names], axis=1).astype(np.float32))
counts, hidden = np.concatenate(counts), np.concatenate(blocks)
exact = r.raw_scores(hidden, layer)
print("%d events, %d jets; hidden features: %.1f%% zero, range %.3g to %.3g" % (
    len(counts), len(hidden), 100 * np.mean(hidden == 0), hidden.min(), hidden.max()))


def size(columns):
    out = "size_hidden_tmp.root"
    with uproot.recreate(out, compression=uproot.LZMA(9)) as f:
        data = {"FatJet": ak.zip({"v%03d" % i: ak.unflatten(columns[:, i], counts) for i in range(columns.shape[1])})}
        f.mktree("t", {"FatJet": data["FatJet"].type.content if hasattr(data["FatJet"].type, "content") else data["FatJet"].type}).extend(data)
    with uproot.open(out) as f:
        total = sum(b.compressed_bytes for b in f["t"].branches if b.name != "nFatJet")
    os.remove(out)
    return total / 1e3 / len(counts)


print("374 scores, 12 bits:      %6.3f kB per event" % size(r.round_mantissa(exact, 12)))
for bits in (12, 10, 8, 7, 6):
    h = r.round_mantissa(hidden, bits)
    again = r.raw_scores(h, layer)
    ok = exact > 1e-4
    rel = np.abs(again - exact)[ok] / exact[ok]
    print("256 features, %2d bits:    %6.3f kB per event; scores made from them: largest change %.1e, relative (score > 1e-4) median %.1e, 99%% %.1e, max %.1e" % (
        bits, size(h), np.abs(again - exact).max(), np.median(rel), np.quantile(rel, 0.99), rel.max()))
