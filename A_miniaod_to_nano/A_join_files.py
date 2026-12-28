"""Join the many small Nano files of one sample into a few larger ones (python 2 or 3, in the CMSSW environment):

    python A_join_files.py join  <joined file> <list of files>          make one joined file and compare it with its inputs
    python A_join_files.py count <list of files>                        events kept, events read and files, for the final check

All events are kept, the histograms with the sums over all events are added, and the trees Runs and LuminosityBlocks keep every
entry. Files with 0 events give only their sums. The joined file is written only if nothing differs from the inputs."""
from __future__ import print_function
import collections
import os
import subprocess
import sys

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kError
ROOT.PyConfig.IgnoreCommandLineOptions = True
TREES = ("Events", "Runs", "LuminosityBlocks")
DROP = ("ParameterSets", "MetaData")   # the cmsRun configuration, 2.4 MB per file
LABEL = ("tag", "untagged")            # the release; hadd would keep one per file
CLUSTER = 1000      # events: smaller blocks than this (small inputs) are written again as larger ones, which read faster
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


def same(a, b):
    """Is this the same content? Sums may differ by rounding, because the order of adding differs."""
    def close(x, y):
        return abs(x - y) <= 1e-6 * max(abs(x), abs(y), 1e-30)
    if a[0] != b[0] or a[3] != b[3] or set(a[1]) != set(b[1]) or set(a[2]) != set(b[2]):
        return False
    return all(len(a[1][k]) == len(b[1][k]) and all(close(x, y) for x, y in zip(a[1][k], b[1][k])) for k in a[1]) and \
        all(close(a[2][k], b[2][k]) for k in a[2])


def prepare(paths):
    """Give all local copies the same variables of Events. Returns the names left out or filled, for the log."""
    kinds = {}
    for path in paths:
        f = open_file(path)
        t = f.Get("Events")
        kinds[path] = (t.GetEntries(), branches(t))
        f.Close()
    filled = [k for n, k in kinds.values() if n] or [max((k for _, k in kinds.values()), key=len)]
    wanted = collections.Counter(filled).most_common(1)[0][0]
    model = next(p for p in paths if kinds[p][1] == wanted)
    left_out = set()
    for path in paths:
        n, have = kinds[path]
        if have == wanted:
            continue
        if n and wanted - have:
            sys.exit("%s has no %s" % (path, ", ".join(sorted(wanted - have)[:10])))
        left_out |= have - wanted if n else set()
        f = open_file(path if n else model)
        t = f.Get("Events")
        for name in have - wanted if n else ():
            t.SetBranchStatus(name, 0)
        out = ROOT.TFile(path + ".new", "RECREATE")
        out.cd()
        new = t.CloneTree(-1 if n else 0, "fast" if n else "")
        new.Write("", ROOT.TObject.kOverwrite)
        source = f if n else open_file(path)
        out.cd()
        for key in sorted({k.GetName() for k in source.GetListOfKeys()} - {"Events"}):
            x = source.Get(key)
            if x.InheritsFrom("TTree"):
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
    n, blocks, it = t.GetEntries(), 0, t.GetClusterIterator(0)
    while it() < n:
        blocks += 1
    if not n or n / float(blocks) >= CLUSTER or blocks == 1:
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
    # -fk: overwrite, and the same compression as the inputs. ROOT 6.14 takes neither -f with it nor @list, and then ends
    # with code 0 without some of the files; the comparison below would find that. It has also hung once.
    with open("hadd.log", "w") as log:
        code = subprocess.call(["timeout", "3600", "hadd", "-fk", "-n", "50", "joined.root"] + local, stdout=log, stderr=subprocess.STDOUT)
    if code:
        sys.exit("hadd failed:\n" + open("hadd.log").read()[-3000:])
    again = larger_blocks("joined.root")
    after = content(["joined.root"], names)
    if not same(before, after):
        sys.exit("the joined file differs from its inputs:\n%s\n%s" % (before[0], after[0]))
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
