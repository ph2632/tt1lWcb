#!/usr/bin/env python3
"""A0: list the MiniAODv2 (UL) inputs of the tt1l W->cb analysis and measure them.

For each year it asks DAS which datasets exist, and stores events, files, size
and the sites that hold a full copy on disk. It only reads: no jobs, no downloads.

Needs a valid grid proxy (X509_USER_PROXY) and /cvmfs. Examples:
    python3 A0_List_MiniAOD_Run2.py -years 2017 -only Vcb
    python3 A0_List_MiniAOD_Run2.py -years 2016APV 2016noAPV 2017 2018
Output: samples_<year>.json (input of A1) and a table on the screen.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

CAMPAIGN = {
    "2016APV":  "RunIISummer20UL16MiniAODAPVv2",
    "2016noAPV": "RunIISummer20UL16MiniAODv2",
    "2017":     "RunIISummer20UL17MiniAODv2",
    "2018":     "RunIISummer20UL18MiniAODv2",
}

# MC processes: the primary datasets in Youpeng's 2017 custom Nano (list of 8 Dec 2026).
MC = """
TTToSemiLeptonic_Vcb_TuneCP5_13TeV-powheg-pythia8
TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8
TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8
TTToHadronic_TuneCP5_13TeV-powheg-pythia8
TTToSemiLeptonic_bbDPS_TuneCP5_13TeV-powheg-pythia8
TTTo2L2Nu_bbDPS_TuneCP5_13TeV-powheg-pythia8
TTToHadronic_bbDPS_TuneCP5_13TeV-powheg-pythia8
TTbb_4f_TTToSemiLeptonic_TuneCP5-Powheg-Openloops-Pythia8
ST_s-channel_4f_hadronicDecays_TuneCP5_13TeV-amcatnlo-pythia8
ST_s-channel_4f_leptonDecays_TuneCP5_13TeV-amcatnlo-pythia8
ST_t-channel_antitop_4f_InclusiveDecays_TuneCP5_13TeV-powheg-madspin-pythia8
ST_t-channel_top_4f_InclusiveDecays_TuneCP5_13TeV-powheg-madspin-pythia8
ST_tW_antitop_5f_inclusiveDecays_TuneCP5_13TeV-powheg-pythia8
ST_tW_top_5f_inclusiveDecays_TuneCP5_13TeV-powheg-pythia8
ST_tW_antitop_5f_NoFullyHadronicDecays_TuneCP5_13TeV-powheg-pythia8
ST_tW_top_5f_NoFullyHadronicDecays_TuneCP5_13TeV-powheg-pythia8
TTWJetsToLNu_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8
TTWJetsToQQ_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8
TTZToLLNuNu_M-10_TuneCP5_13TeV-amcatnlo-pythia8
TTZToQQ_TuneCP5_13TeV-amcatnlo-pythia8
TWZ-Zto2Q_TuneCP5_13TeV_madgraph-pythia8
ttHToNonbb_M125_TuneCP5_13TeV-powheg-pythia8
ttHToTauTau_M125_TuneCP5_13TeV-powheg-pythia8
WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8
WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8
WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8
DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8
DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8
WJetsToQQ_HT-200to400_TuneCP5_13TeV-madgraphMLM-pythia8
WJetsToQQ_HT-400to600_TuneCP5_13TeV-madgraphMLM-pythia8
WJetsToQQ_HT-600to800_TuneCP5_13TeV-madgraphMLM-pythia8
WJetsToQQ_HT-800toInf_TuneCP5_13TeV-madgraphMLM-pythia8
ZJetsToQQ_HT-200to400_TuneCP5_13TeV-madgraphMLM-pythia8
ZJetsToQQ_HT-400to600_TuneCP5_13TeV-madgraphMLM-pythia8
ZJetsToQQ_HT-600to800_TuneCP5_13TeV-madgraphMLM-pythia8
ZJetsToQQ_HT-800toInf_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT300to500_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT500to700_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT700to1000_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT1000to1500_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT1500to2000_TuneCP5_13TeV-madgraphMLM-pythia8
QCD_HT2000toInf_TuneCP5_13TeV-madgraphMLM-pythia8
WWTo1L1Nu2Q_4f_TuneCP5_13TeV-amcatnloFXFX-pythia8
WZTo2Q2L_mllmin4p0_TuneCP5_13TeV-amcatnloFXFX-pythia8
WW_TuneCP5_13TeV-pythia8
WZ_TuneCP5_13TeV-pythia8
ZZ_TuneCP5_13TeV-pythia8
""".split()

# Data: single-lepton datasets from NanoTTH-Wcb/productions/data/*.conf. Five 2018 versions
# listed there are INVALID in DAS (checked 26 Dec 2026) and are replaced by the valid ones.
# 2017 G and H are left out: they are special runs (5 TeV, low pileup).
DATA = {
    "2016APV": ["/Single%s/Run2016%s_UL2016_MiniAODv2-%s/MINIAOD" % t for t in (
        ("Muon", "B-ver2_HIPM", "v2"), ("Muon", "C-HIPM", "v2"), ("Muon", "D-HIPM", "v2"),
        ("Muon", "E-HIPM", "v2"), ("Muon", "F-HIPM", "v2"),
        ("Electron", "B-ver2_HIPM", "v2"), ("Electron", "C-HIPM", "v2"), ("Electron", "D-HIPM", "v2"),
        ("Electron", "E-HIPM", "v5"), ("Electron", "F-HIPM", "v2"))],
    "2016noAPV": ["/Single%s/Run2016%s-UL2016_MiniAODv2-v2/MINIAOD" % (l, r)
                 for l in ("Muon", "Electron") for r in "FGH"],
    "2017": ["/Single%s/Run2017%s-UL2017_MiniAODv2-v1/MINIAOD" % (l, r)
             for l in ("Muon", "Electron") for r in "BCDEF"],
    "2018": ["/%s/Run2018%s-UL2018_MiniAODv2_GT36-%s/MINIAOD" % t for t in (
        ("SingleMuon", "A", "v2"), ("SingleMuon", "B", "v2"), ("SingleMuon", "C", "v3"), ("SingleMuon", "D", "v2"),
        ("EGamma", "A", "v1"), ("EGamma", "B", "v1"), ("EGamma", "C", "v1"), ("EGamma", "D", "v3"))],
}


def das(query):
    """Run one DAS query and return its JSON records. Raises on any failure."""
    p = subprocess.run([DASGO, "-query", query, "-json"], capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or (p.stderr.strip() and not p.stdout.strip()):
        raise RuntimeError("DAS failed for '%s': %s" % (query, (p.stderr or p.stdout).strip()[:300]))
    return json.loads(p.stdout or "[]")


def find_mc(primary, year):
    # "-106X" right after the campaign keeps the nominal samples and drops the special
    # pileup and tracking productions.
    if year.startswith("2016") and primary.startswith("QCD_HT"):
        primary = primary.replace("TuneCP5_13TeV", "TuneCP5_PSWeights_13TeV")  # their name in 2016
    recs = das("dataset=/%s/%s-106X*/MINIAODSIM" % (primary, CAMPAIGN[year]))
    return sorted({d["name"] for r in recs for d in r.get("dataset", []) if d.get("name")})


def measure(dataset):
    summary = {}
    for rec in das("summary dataset=%s" % dataset):
        for s in rec.get("summary", [rec]):
            if s.get("nfiles"):
                summary = s
    sites = sorted({s["name"] for r in das("site dataset=%s" % dataset) for s in r.get("site", [])
                    if s.get("kind", "").lower() == "disk" and s.get("name")
                    and s.get("nfiles") and s.get("nfiles") == s.get("total_files")})
    size = summary.get("file_size", summary.get("size", 0))
    return {"dataset": dataset, "events": summary.get("nevents", 0), "files": summary.get("nfiles", 0),
            "size_TB": round(size / 1e12, 4), "full_on_disk_at": sites}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-years", nargs="+", choices=list(CAMPAIGN), default=["2017"])
    ap.add_argument("-only", help="keep only samples whose name contains this text, e.g. Vcb")
    ap.add_argument("-outdir", default=".")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    problems = []
    for year in args.years:
        rows = []
        wanted = [("MC", p) for p in MC] + [("Data", d) for d in DATA[year]]
        wanted = [(k, n) for k, n in wanted if not args.only or args.only in n]
        start = time.time()
        print("\n%s: asking DAS for %d samples" % (year, len(wanted)), flush=True)
        for i, (kind, name) in enumerate(wanted, 1):
            try:
                found = find_mc(name, year) if kind == "MC" else [name]
                if not found:
                    problems.append("%s: not in DAS: %s" % (year, name))
                if len(found) > 1:
                    problems.append("%s: %d datasets match, choose or combine: %s" % (year, len(found), name))
                for dataset in found:
                    row = dict(kind=kind, **measure(dataset))
                    if not row["files"]:
                        problems.append("%s: no files reported: %s" % (year, dataset))
                    elif not row["full_on_disk_at"]:
                        problems.append("%s: no full disk copy (may be on tape): %s" % (year, dataset))
                    rows.append(row)
                    print("[%3d/%d %4.0f s] %-4s %8.1fM ev %6d files %8.3f TB  %s" % (
                        i, len(wanted), time.time() - start, kind, row["events"] / 1e6, row["files"], row["size_TB"], dataset), flush=True)
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as err:
                problems.append("%s: query failed: %s (%s)" % (year, name, err))
        tag = year + ("_" + args.only if args.only else "")
        path = os.path.join(args.outdir, "samples_%s.json" % tag)
        with open(path, "w") as f:
            json.dump(rows, f, indent=1)
        for kind in ("MC", "Data"):
            sel = [r for r in rows if r["kind"] == kind]
            print("TOTAL %s %s: %d datasets, %.1fM events, %d files, %.2f TB of MiniAOD" % (
                year, kind, len(sel), sum(r["events"] for r in sel) / 1e6,
                sum(r["files"] for r in sel), sum(r["size_TB"] for r in sel)))
        print("written:", path)
    if problems:
        print("\nTO CHECK (%d):" % len(problems))
        print("\n".join("  " + p for p in problems))
        return 1
    return 0


if __name__ == "__main__":
    DASGO = shutil.which("dasgoclient") or "/cvmfs/cms.cern.ch/common/dasgoclient"
    if not os.path.exists(DASGO):
        sys.exit("dasgoclient not found: run this on lxplus")
    sys.exit(main())
