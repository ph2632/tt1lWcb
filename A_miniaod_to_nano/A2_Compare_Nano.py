#!/usr/bin/env python3
"""A2: check that two custom Nano files of the same MiniAOD are consistent.

Events are matched by (run, luminosityBlock, event). Every common branch is classed as
identical, close (float rounding) or different. The verdict depends only on KEY, the
branches the analysis relies on; other differences are listed for information.

    python3 A2_Compare_Nano.py ours.root                  reference = Youpeng's file, found by name
    python3 A2_Compare_Nano.py ours.root reference.root -report compare.txt
    python3 A2_Compare_Nano.py ours.root -list variables.md          also list all variables
Needs uproot 4 or newer; if it is missing, the script restarts itself with tt1lWcb/.venv.
"""
import argparse
import glob
import os
import re
import sys
import time

try:
    import awkward as ak
    import numpy as np
    import uproot
except ImportError:
    _venv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".venv", "bin", "python")
    if os.environ.get("A2_RESTARTED") or not os.path.exists(_venv):
        sys.exit("uproot and awkward are needed, and %s does not provide them" % _venv)
    os.environ["A2_RESTARTED"] = "1"
    os.execv(_venv, [_venv] + sys.argv)

from A_core import short_name

REFERENCE = "/eos/user/y/youpeng/CustomizedNanoAOD/V0"   # <year>/<MC or Data>/<sample>/<campaign>

KEY = """nMuon Muon_pt Muon_eta Muon_mediumId Muon_pfRelIso04_all nElectron Electron_pt Electron_eta
nJet Jet_pt Jet_eta Jet_mass Jet_btagDeepFlavB Jet_ParticleNetAK4_probb Jet_ParticleNetAK4_probbb
Jet_ParticleNetAK4_probc nFatJet FatJet_pt FatJet_eta FatJet_msoftdrop FatJet_tau1 FatJet_tau2
FatJet_inclParTMDV2_probHbc FatJet_inclParTMDV2_probHbb FatJet_inclParTMDV2_probTopbWc
FatJet_inclParTMDV2_probQCDb FatJet_inclParTMDV2_resonanceMassCorr MET_pt PuppiMET_pt PV_npvs
genWeight Pileup_nTrueInt nGenPart GenPart_pdgId""".split()
IDS = ["run", "luminosityBlock", "event"]


def find_reference(ours):
    """Youpeng's Nano made from the same MiniAOD file. Our file name is
    <sample>_<start of the MiniAOD file name>[_<job>_of_<jobs> or _ev<first>-<last>].root"""
    m = re.match(r"(.+)_([0-9A-F]{8}(?:-[0-9A-F-]{27})?)(?:_ev\d+-\d+|_\d+(?:_of_\d+)?)?(?:_allParT|_37scores)?(?:_allvars)?\.root$", os.path.basename(ours))
    found = []
    for d in glob.glob(REFERENCE + "/*/*/*/*") if m else []:
        primary, processed = d.split("/")[-2:]
        if primary.endswith("_old"):   # superseded copy next to the 2017 signal
            continue
        if m.group(1) in (short_name(primary), short_name(primary) + "_" + processed.split("-")[0],
                          short_name(primary) + "".join(re.findall(r"_ext\d+", processed)[:1])):
            found += glob.glob("%s/%s*.root" % (d, m.group(2)))
    if len(found) != 1:
        sys.exit("%d reference files found for %s; give the reference as second argument" % (len(found), ours))
    return found[0]


def collection(name, names):
    m = re.match(r"([A-Za-z0-9]+)_", name)
    head = m.group(1) if m else name
    if "n" + head in names:
        return head
    return "HLT/L1/Flag" if head in ("HLT", "L1", "Flag", "HLTriggerFirstPath") else "event level"


def write_list(tree, path):
    names = set(tree.keys())
    groups = {}
    for b in tree.branches:
        groups.setdefault(collection(b.name, names), []).append((b.name, b.title))
    with open(path, "w") as f:
        f.write("# Variables in %s\n\n%d branches in Events.\n\n" % (tree.file.file_path.split("/")[-1], len(names)))
        for g in sorted(groups):
            f.write("- %s: %d\n" % (g, len(groups[g])))
        for g in sorted(groups):
            f.write("\n## %s (%d)\n\n" % (g, len(groups[g])))
            for name, title in sorted(groups[g]):
                f.write("- `%s`%s\n" % (name, "" if title in ("", name) else ": " + title.replace("\n", " ")))
    print("%d branches written to %s" % (len(names), path))


def read_ids(tree):
    a = tree.arrays(IDS, library="np")
    ids = list(zip(*(a[k].tolist() for k in IDS)))
    if len(set(ids)) != len(ids):
        sys.exit("duplicate events in one file, cannot match")
    return ids


def compare(x, y, rtol):
    """Return (class, largest relative difference, fraction of differing entries)."""
    if x.ndim > 1:
        if ak.any(ak.num(x) != ak.num(y)):
            return "different", None, float(ak.mean(ak.num(x) != ak.num(y)))
        x, y = ak.flatten(x, axis=None), ak.flatten(y, axis=None)
    x, y = ak.to_numpy(x), ak.to_numpy(y)
    if len(x) == 0:
        return "empty", 0.0, 0.0
    if x.dtype.kind != "f":
        frac = float(np.mean(x != y))
        return ("identical" if frac == 0 else "different"), None, frac
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if same.all():
        return "identical", 0.0, 0.0
    x, y = x[~same].astype(float), y[~same].astype(float)
    with np.errstate(all="ignore"):
        rel = np.abs(x - y) / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    worst = float(np.max(np.where(np.isfinite(rel), rel, np.inf)))
    return ("close" if worst < rtol else "different"), worst, float(np.mean(~same))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ours")
    ap.add_argument("reference", nargs="?")
    ap.add_argument("-rtol", type=float, default=1e-2, help="relative tolerance for 'close' (default 0.01)")
    ap.add_argument("-report", help="write the full branch-by-branch result here")
    ap.add_argument("-list", help="write the list of variables of the first file here")
    args = ap.parse_args()
    start = time.time()
    args.reference = args.reference or find_reference(args.ours)
    print("INPUT      ours       %s\n           reference  %s" % (args.ours, args.reference))
    print("OUTPUT     report     %s\n           variables  %s\n" % (args.report or "not written", args.list or "not written"))
    ours = uproot.open(args.ours)["Events"]
    if args.list:
        write_list(ours, args.list)
    ref = uproot.open(args.reference)["Events"]

    ids_o, ids_r = read_ids(ours), read_ids(ref)
    where = {e: i for i, e in enumerate(ids_r)}
    pairs = [(i, where[e]) for i, e in enumerate(ids_o) if e in where]
    print("events: ours %d, reference %d, in common %d" % (len(ids_o), len(ids_r), len(pairs)))
    if not pairs:
        print("VERDICT: NOT CONSISTENT, no common events")
        return 1
    io, ir = (np.array(c) for c in zip(*pairs))
    b_o, b_r = set(ours.keys()), set(ref.keys())
    print("branches: ours %d, reference %d, in common %d" % (len(b_o), len(b_r), len(b_o & b_r)))
    lines = []
    for title, only in (("only in ours", b_o - b_r), ("only in the reference", b_r - b_o)):
        print("  %s: %d %s" % (title, len(only), " ".join(sorted(only)[:12])))
        lines += ["%-10s %s" % (title, b) for b in sorted(only)]
    result, stop = {}, int(ir.max()) + 1
    common = sorted(b_o & b_r)
    for n, b in enumerate(common, 1):
        if sys.stdout.isatty() and (n % 10 == 0 or n == len(common)):
            k = 30 * n // len(common)
            print("\r[%s] %d/%d branches  elapsed %.0f s " % (
                "#" * k + "." * (30 - k), n, len(common), time.time() - start), end="" if n < len(common) else "\n", flush=True)
        try:
            x = ours[b].array(library="ak")[io]
            y = ref[b].array(library="ak", entry_stop=stop)[ir]
            result[b] = compare(x, y, args.rtol)
        except Exception as err:
            result[b] = ("unreadable", None, 0.0)
            lines.append("error %s: %s" % (b, err))
        cls, worst, frac = result[b]
        lines.append("%-10s %-60s worst=%s frac=%.4f" % (cls, b, "-" if worst is None else "%.2g" % worst, frac))
    for cls in ("identical", "close", "different", "empty", "unreadable"):
        print("  %-10s %d" % (cls, sum(r[0] == cls for r in result.values())))
    diff = [(r[2], b) for b, r in result.items() if r[0] == "different"]
    for frac, b in sorted(diff, reverse=True)[:25]:
        print("    differs: %-55s in %.1f%% of entries" % (b, 100 * frac))
    if args.report:
        with open(args.report, "w") as f:
            f.write("\n".join(lines) + "\n")
    missing = [k for k in KEY if k not in b_o]
    bad = [k for k in KEY if k in result and result[k][0] in ("different", "unreadable")]
    unchecked = [k for k in KEY if k in b_o and k not in result or result.get(k, ("",))[0] == "empty"]
    print("key branches: %d, missing in ours: %s, different: %s, not checkable: %s" % (
        len(KEY), missing or "none", bad or "none", unchecked or "none"))
    ok = not missing and not bad and not unchecked
    print("VERDICT:", "CONSISTENT" if ok else "CHECK THE KEY BRANCHES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
