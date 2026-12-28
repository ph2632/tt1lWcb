#!/usr/bin/env python3
"""List the Run 3 MiniAOD samples related to the tt1l W->cb analysis. Reads DAS only.

    python3 find_run3_samples.py -out DIR [-years 2024 2022 ...]
Writes in DIR: all_<period>.txt (every MiniAOD dataset of the campaign, with DAS status),
mc_<period>.tsv and data.tsv (related samples: group, events, files, GB, status, sites on disk).
At most 2 DAS queries run at once. A failed query is reported and written as '?'.
"""
import argparse, json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor

DAS = "/cvmfs/cms.cern.ch/common/dasgoclient"
MC = {"2024": "RunIII2024Summer24MiniAODv6", "2022": "Run3Summer22MiniAODv4",
      "2022EE": "Run3Summer22EEMiniAODv4", "2023": "Run3Summer23MiniAODv4",
      "2023BPix": "Run3Summer23BPixMiniAODv4"}
GROUPS = [  # first match wins; tested on the primary dataset name
    ("signal", r"Vcb|Wcb|WtoCB|WtoBC|CKM|Wto[Bb][Cc]|to[Cc][Bb]"),
    ("tt_DPS", r"^TT.*DPS"),
    ("tt+bb", r"^TT(bb|BB|to.*BB|.*4b)|^tt[bB][bB]"),
    ("ttH", r"^(tt|TT)H"),
    ("ttV", r"^TT(W|Z|LNu|LL|NuNu|QQ|G?-?1Jets|toLNu.*[WZ])|^TT[WZ]"),
    ("tWZ/tZ", r"^(TWZ|TZW|TZ|tZq|TWLL|TbarW.*Z|TW.*Zto)"),
    ("tt", r"^TT(to|_|-)"),
    ("single_top", r"^(TW|TbarW|TBbar|TbarB|TbarQ|TQ|ST_|TbarBQ|TBbarQ)"),
    ("W+jets_lep", r"^W(to(LNu|ENu|MuNu|TauNu|L)|JetsToLNu|\dJets)"),
    ("DY", r"^DY"),
    ("V+jets_had", r"^(W|Z)(to(2Q|QQ|BB|CC)|JetsToQQ)|^V(to|Jets)"),
    ("QCD", r"^QCD"),
    ("diboson", r"^(WW|WZ|ZZ)(to|_|-)"),
]
DATA = ["/{}/Run2022*/MINIAOD", "/{}/Run2023*/MINIAOD", "/{}/Run2024*/MINIAOD"]
PDS = ["Muon", "Muon0", "Muon1", "SingleMuon", "EGamma", "EGamma0", "EGamma1"]
ERRORS = []


def das(query, tries=3):
    for _ in range(tries):
        p = subprocess.run([DAS, "-query=" + query, "-json"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        try:
            return json.loads(p.stdout)
        except ValueError:
            err = (p.stderr or p.stdout).strip()[:200]
    ERRORS.append("%s: %s" % (query, err))
    return None


def datasets(pattern):
    """{name: status} for all statuses."""
    rec = das("dataset status=* dataset=%s" % pattern)
    out = {}
    for r in rec or []:
        for d in r.get("dataset", []):
            if d.get("name"):
                out[d["name"]] = d.get("status") or d.get("dataset_access_type") or out.get(d["name"], "?")
    return out


def info(name):
    ev = files = gb = "?"
    for r in das("summary dataset=%s" % name) or []:
        for s in r.get("summary", []):
            if "nevents" in s or "num_event" in s:
                ev = s.get("nevents", s.get("num_event"))
                files = s.get("nfiles", s.get("num_file"))
                gb = "%.0f" % ((s.get("file_size") or 0) / 1e9)
    disk = set()
    rec = das("site dataset=%s" % name)
    for r in rec or []:
        for s in r.get("site", []):
            n = s.get("name", "")
            frac = str(s.get("dataset_fraction", s.get("block_completion", "")))
            if n and not re.search("Tape|_MSS|_Buffer", n) and frac.startswith("100"):
                disk.add(n)
    return ev, files, gb, "?" if rec is None else ",".join(sorted(disk)) or "none complete"


def table(path, rows):
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(info, [r[1] for r in rows]))
    with open(path, "w") as f:
        f.write("group\tdataset\tstatus\tevents\tfiles\tGB\tdisk\n")
        for r, i in zip(rows, res):
            f.write("\t".join(str(x) for x in r + i) + "\n")
    print("%-28s %5d samples" % (os.path.basename(path), len(rows)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-out", required=True)
    p.add_argument("-years", nargs="*", default=list(MC) + ["data"])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for y in a.years:
        if y == "data":
            found = {}
            for pd in PDS:
                for t in DATA:
                    found.update(datasets(t.format(pd)))
            keep = [(n.split("/")[1], n, s) for n, s in sorted(found.items()) if s == "VALID"]
            table(os.path.join(a.out, "data.tsv"), keep)
            continue
        found = datasets("/*/%s*/MINIAODSIM" % MC[y])
        with open(os.path.join(a.out, "all_%s.txt" % y), "w") as f:
            f.writelines("%s\t%s\n" % (n, s) for n, s in sorted(found.items()))
        rows = []
        for n, s in sorted(found.items()):
            g = next((g for g, r in GROUPS if re.search(r, n.split("/")[1])), None)
            if g and s in ("VALID", "PRODUCTION"):
                rows.append((g, n, s))
        print("%s: %d MiniAOD datasets, %d related" % (y, len(found), len(rows)), flush=True)
        # signal samples carry W masses/variations too: sizes only for the first 1500
        table(os.path.join(a.out, "mc_%s.tsv" % y), rows[:1500])
    for e in ERRORS:
        print("FAILED", e)


if __name__ == "__main__":
    main()
