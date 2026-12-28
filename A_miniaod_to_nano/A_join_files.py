"""Join the many small Nano files of one sample into a few larger ones (python 2 or 3, in the CMSSW environment):

    python A_join_files.py join  <joined file> <list of files>          make one joined file and compare it with its inputs
    python A_join_files.py count <list of files>                        events kept, events read and files, for the final check

All events are kept, the histograms with the sums over all events are added, and the trees Runs and LuminosityBlocks keep every
entry. Files with 0 events give only their sums. The joined file is written only if nothing differs from the inputs."""
from __future__ import print_function
import array
import collections
import os
import re
import subprocess
import sys

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kError
ROOT.PyConfig.IgnoreCommandLineOptions = True
TREES = ("Events", "Runs", "LuminosityBlocks")
DROP = ("ParameterSets", "MetaData")   # the cmsRun configuration, 2.4 MB per file
PS = frozenset(("nPSSumw", "PSSumw"))   # in Runs; missing if no event of a job passed the cuts before the weights are read
LABEL = ("tag", "untagged")            # the release; hadd would keep one per file
CLUSTER = 1000      # events: smaller blocks than this (small inputs) are written again as larger ones, which read faster
GROUP = 100         # files joined at once: hadd takes over an hour for 2000 files, because it writes the growing list of blocks again and again
CHECK = ("nJet", "nFatJet", "nMuon", "nElectron", "MET_pt", "Jet_pt", "FatJet_pt", "FatJet_msoftdrop", "Muon_pt", "Electron_pt")


def open_file(path, mode="READ"):
    f = ROOT.TFile.Open(path, mode)
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % path)
    return f


def branches(tree):
    return frozenset(b.GetName() for b in tree.GetListOfBranches())


def bins(h):
    return [h.GetBinContent(i) for i in range(h.GetNcells())] + [h.GetEntries()]


def content(paths, names):
    """What must be the same before and after: entries of each tree, histograms, generated events, and sums over the
    events: of run, lumi and event number, and of some variables."""
    entries, histograms, sums = collections.Counter(), {}, collections.defaultdict(float)
    ids = 0
    for path in paths:
        f = open_file(path)
        for key in {k.GetName() for k in f.GetListOfKeys()}:
            x = f.Get(key)
            if x.InheritsFrom("TTree"):
                if key in TREES:
                    entries[key] += x.GetEntries()
            elif x.InheritsFrom("TH1"):
                old = histograms.get(key)
                histograms[key] = [a + b for a, b in zip(old, bins(x))] if old else bins(x)
        runs, events = f.Get("Runs"), f.Get("Events")
        for name in ("genEventCount", "genEventSumw", "genEventSumw2"):
            if runs.GetBranch(name):
                for row in runs:
                    sums[name] += getattr(row, name)
        if runs.GetBranch("genEventSumw"):
            for name in ("LHEScaleSumw", "LHEPdfSumw", "PSSumw"):   # relative to genEventSumw
                if runs.GetBranch(name):
                    for row in runs:
                        for i, x in enumerate(getattr(row, name)):
                            sums["%s[%d]" % (name, i)] += row.genEventSumw * x
                elif name == "PSSumw" and "allPSWeight" in histograms:   # prepare() fills them from this histogram
                    h = f.Get("allPSWeight")
                    for i in range(h.GetNbinsX()):
                        sums["PSSumw[%d]" % i] += h.GetBinContent(i + 1)
        if events.GetEntries():
            events.SetBranchStatus("*", 0)
            for name in ("run", "luminosityBlock", "event") + tuple(names):
                events.SetBranchStatus(name, 1)
                if name.startswith(("Jet_", "FatJet_", "Muon_", "Electron_")):
                    events.SetBranchStatus("n" + name.split("_")[0], 1)
            for row in events:
                ids = (ids + hash((int(row.run), int(row.luminosityBlock), int(row.event)))) % 2 ** 61
                for name in names:
                    value = getattr(row, name)
                    sums[name] += sum(value) if hasattr(value, "__len__") else value
        f.Close()
    return entries, histograms, sums, ids


def check_ps(result):
    """The sums of PSWeight in Runs must be those of the histogram over all events."""
    sums, h = result[2], result[1].get("allPSWeight")
    found = [sums["PSSumw[%d]" % i] for i in range(sum(k.startswith("PSSumw[") for k in sums))]
    if h and found and (len(found) != len(h) - 3 or any(abs(x - y) > 1e-4 * abs(y) for x, y in zip(found, h[1:]))):
        sys.exit("PSSumw of Runs differs from allPSWeight:\n%s\n%s" % (found, h))


def same(a, b):
    """Is this the same content? Sums may differ by rounding, because the order of adding differs."""
    def close(x, y):
        return abs(x - y) <= 1e-6 * max(abs(x), abs(y), 1e-30)
    if a[0] != b[0] or a[3] != b[3] or set(a[1]) != set(b[1]) or set(a[2]) != set(b[2]):
        return False
    return all(len(a[1][k]) == len(b[1][k]) and all(close(x, y) for x, y in zip(a[1][k], b[1][k])) for k in a[1]) and \
        all(close(a[2][k], b[2][k]) for k in a[2])


def copy_runs(source, wanted, path):
    """Copy Runs to the open file. A Runs without PSSumw gets it from allPSWeight, the same sums over all events: hadd
    leaves out the whole entry of a tree with fewer variables, and with it genEventSumw."""
    old = source.Get("Runs")
    new = old.CloneTree(-1, "fast")
    missing = wanted - branches(old)
    if missing:
        h, total = source.Get("allPSWeight"), sum(row.genEventSumw for row in old)
        if missing != PS or not h or not total:
            sys.exit("%s: Runs has no %s" % (path, ", ".join(sorted(missing))))
        number = array.array("I", [h.GetNbinsX()])
        values = array.array("d", [h.GetBinContent(i + 1) / total for i in range(number[0])])
        added = [new.Branch("nPSSumw", number, "nPSSumw/i"), new.Branch("PSSumw", values, "PSSumw[nPSSumw]/D")]
        for _ in range(new.GetEntries()):
            for x in added:
                x.Fill()
    new.Write("", ROOT.TObject.kOverwrite)


def prepare(paths):
    """Give all local copies the same variables. Returns the names of Events that are left out, for the log."""
    kinds, runs, blocks = {}, {}, set()
    for path in paths:
        f = open_file(path)
        t = f.Get("Events")
        kinds[path] = (t.GetEntries(), branches(t))
        runs[path] = branches(f.Get("Runs"))
        blocks.add(branches(f.Get("LuminosityBlocks")))
        f.Close()
    if len(blocks) != 1:
        sys.exit("LuminosityBlocks has not the same variables in all files")
    all_runs = frozenset().union(*runs.values())
    filled = [k for n, k in kinds.values() if n] or [max((k for _, k in kinds.values()), key=len)]
    wanted = collections.Counter(filled).most_common(1)[0][0]
    model = next(p for p in paths if kinds[p][1] == wanted)
    left_out = set()
    for path in paths:
        n, have = kinds[path]
        if have == wanted and runs[path] == all_runs:
            continue
        if n and wanted - have:
            sys.exit("%s has no %s" % (path, ", ".join(sorted(wanted - have)[:10])))
        left_out |= have - wanted if n else set()
        source = open_file(path)
        f = source if n else open_file(model)
        t = f.Get("Events")
        for name in have - wanted if n else ():
            t.SetBranchStatus(name, 0)
        # the compression of the inputs: with another one hadd copies event by event, which crashes in ROOT 6.14
        out = ROOT.TFile(path + ".new", "RECREATE", "", source.GetCompressionSettings())
        out.cd()
        new = t.CloneTree(-1 if n else 0, "fast" if n else "")
        new.Write("", ROOT.TObject.kOverwrite)
        for key in sorted({k.GetName() for k in source.GetListOfKeys()} - {"Events"}):
            x = source.Get(key)
            out.cd()
            if key == "Runs":
                copy_runs(source, all_runs, path)
            elif x.InheritsFrom("TTree"):
                x.CloneTree(-1, "fast").Write("", ROOT.TObject.kOverwrite)
            else:
                x.Write(key)
        out.Close()
        os.rename(path + ".new", path)
    return sorted(left_out)


def larger_blocks(path):
    """Write Events again if its blocks are small, as after joining files with a few events each."""
    f = open_file(path)
    t = f.Get("Events")
    # not GetClusterIterator: it gives 1 block for 400 joined files with 2 events each
    n, blocks = t.GetEntries(), t.GetBranch("event").GetWriteBasket()
    if not n or n / float(max(1, blocks)) >= CLUSTER or blocks <= 1 + n // CLUSTER:
        f.Close()
        return False
    out = ROOT.TFile(path + ".new", "RECREATE", "", f.GetCompressionSettings())
    for key in sorted({k.GetName() for k in f.GetListOfKeys()}):
        x = f.Get(key)
        out.cd()
        if key == "Events":
            new = x.CloneTree(0)
            new.SetAutoFlush(CLUSTER)
            new.CopyEntries(x)
            new.Write("", ROOT.TObject.kOverwrite)
        elif x.InheritsFrom("TTree"):
            x.CloneTree(-1, "fast").Write("", ROOT.TObject.kOverwrite)
        else:
            x.Write(key)
    out.Close()
    f.Close()
    os.rename(path + ".new", path)
    return True


def without_configuration(paths):
    for n, path in enumerate(paths):
        f = open_file(path)
        extra = {k.GetName() for k in f.GetListOfKeys() if k.GetName() in DROP + (LABEL if n else ())}
        f.Close()
        if extra:
            f = open_file(path, "UPDATE")
            for name in extra:
                f.Delete(name + ";*")
            f.Close()


def hadd(target, paths):
    """hadd, then larger blocks. True if the blocks were written again."""
    # -fk: overwrite, and the same compression as the inputs. ROOT 6.14 takes neither -f with it nor @list, and then ends
    # with code 0 without some of the files; the comparison in join() would find that. It has also hung once.
    with open("hadd.log", "w") as log:
        code = subprocess.call(["timeout", "3600", "hadd", "-fk", "-n", "50", target] + paths, stdout=log, stderr=subprocess.STDOUT)
    with open("hadd.log") as log:
        text = log.read()
    if code or re.search("warning|error", text, re.I):   # it ends with code 0 also if it skipped a file or a tree
        sys.exit("hadd failed with code %d:\n%s" % (code, text[-3000:]))
    return larger_blocks(target)


def join(target, sources):
    local = []
    for n, path in enumerate(sources):
        local.append("in_%05d.root" % n)
        if path.startswith("root://"):
            subprocess.check_call(["xrdcp", "-s", "-f", path, local[-1]])
        else:
            subprocess.check_call(["cp", path, local[-1]])
    f = open_file(max(local, key=os.path.getsize))
    names = [x for x in CHECK if x in branches(f.Get("Events"))]
    f.Close()
    before = content(local, names)
    without_configuration(local)
    left_out = prepare(local)
    if left_out:
        print("not in all files, left out: %s" % ", ".join(left_out))
    again, parts = False, local
    if len(local) > GROUP:   # tiny files: in groups first
        parts = []
        for n in range(0, len(local), GROUP):
            parts.append("part_%03d.root" % (n // GROUP))
            again |= hadd(parts[-1], local[n:n + GROUP])
    again |= hadd("joined.root", parts)
    after = content(["joined.root"], names)
    if not same(before, after):
        sys.exit("the joined file differs from its inputs:\n%s\n%s" % (before[0], after[0]))
    check_ps(after)
    if target.startswith("root://"):
        subprocess.check_call(["xrdcp", "-s", "-f", "-p", "--cksum", "adler32", "joined.root", target])
    else:
        subprocess.check_call(["cp", "joined.root", target])
    print("joined: %d files, %.1f MB -> %.1f MB, %d events%s" % (len(local), sum(map(os.path.getsize, local)) / 1e6,
                                                               os.path.getsize("joined.root") / 1e6, after[0]["Events"],
                                                               ", in larger blocks" if again else ""))


def count(paths):
    kept = read = 0
    for path in paths:
        f = open_file(path)
        kept += f.Get("Events").GetEntries()
        h = f.Get("allEvents")
        read += int(round(h.GetBinContent(1))) if h else f.Get("Events").GetEntries()
        f.Close()
    print("COUNTED %d files, %d events kept, %d events read" % (len(paths), kept, read))


if __name__ == "__main__":
    with open(sys.argv[-1]) as listed:
        given = listed.read().split()
    if sys.argv[1] == "join":
        join(sys.argv[2], given)
    else:
        count(given)
