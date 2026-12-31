"""Shared code of step 01: MiniAODv2 -> custom NanoAODv9 (NanoTuples). For periods after 2018 (Run 3), A_run3.py gives the settings
and the code that differ: release, configuration, early cuts, scores and variables.

01_MiniAOD_to_Nano.py takes the period from -year, A1_MiniAOD_to_Nano_2017.py is fixed to 2017; both call main().
One "task" is one MiniAOD file, or a block of events of it. The same worker script runs a
task on lxplus (-where local) or on HTCondor (-where batch). -where grid makes one CRAB
task per sample from the same cmsRun configuration, see A_grid.py.
"""
import argparse
import collections
import concurrent.futures
import difflib
import getpass
import glob
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import termios
import threading
import time

import A_run3 as run3
from A_skim import PRESELECT
from A_variables import SLIM

RELEASE = "CMSSW_10_6_31"
ARCH = "slc7_amd64_gcc700"
CONTAINER = "/cvmfs/cms.cern.ch/common/cmssw-el7"
REDIRECTOR = "root://cms-xrd-global.cern.ch/"
# The two EOS areas of a user, 1 TB each: (server, folder). All Nano goes to cms (Antonis, 27 Dec 2026), the trees of step B to cern.
AREAS = {"cern": ("root://eosuser.cern.ch", "/eos/user/{0[0]}/{0}"), "cms": ("root://eoscms.cern.ch", "/eos/cms/store/user/{0}")}
NANO_FOLDER = {}   # {year: folder} for a year whose Nano files are not in tt1lWcb/Nano of these areas
# -store ihep: the Nano files go to T2_CN_Beijing, in this folder instead of <outbase>
IHEP = "root://cceos.ihep.ac.cn:1094//eos/ihep/cms/store/user/%s/Antonis_tt1lWcb"
LXPLUS_EVENTS = 2000   # interactive runs with more events get a warning, see lxplus_warning()
PIECES_GB = 50         # -store ihep: room on EOS for the pieces that wait for their merging
LXPLUS_LOAD = 0.8      # and all of them if the load per core of the node is higher than this
LOCAL_LIMIT = 20000   # events; lxplus is shared
SPEED = 10.0          # events/s on one core; 8 to 16 measured on lxplus on 26 Dec 2026
SPEED_BATCH = 5.5     # events/s, mean of 77 batch jobs, 26 Dec 2026
MEMORY = 3000         # MB per core; CERN batch reserves one more core for each further 3 GB
OVERHEAD = 45         # s per run: configuration, conditions, ParT model, output check
# 2017 signal, for (-variables, -part_scores): kB per event, kB per file, number of variables
NANO = {("slim", "all"): (2.4, 2700, 772), ("slim", "selected"): (1.9, 2700, 490),
        ("all", "all"): (3.0, 2800, 1989), ("all", "selected"): (2.6, 2800, 1710)}
# -skim stepB: percentage of the events in the final file, by the start of the sample name. Estimated by step B from the
# official 2017 NanoAODv9 (skim_sizes_2017.txt, 27 Dec 2026). A skimmed event takes 2.7 kB.
KEPT = {name: float(x) / 100 for name, x in (line.split() for line in """
DYJetsToLL_M-10to50 0.007;DYJetsToLL_M-50 0.52;QCD_HT 0.04;ST_s-channel_4f_hadronic 0.02;ST_s-channel_4f_lepton 2.9;ST_t-channel 0.85
ST_tW_antitop_5f_NoFully 8.3;ST_tW_top_5f_NoFully 8.3;ST_tW_antitop_5f_inclusive 18.8;ST_tW_top_5f_inclusive 18.8;TTTo2L2Nu 14.1
TTTo2L2Nu_bbDPS 15.7;TTToHadronic 0.04;TTToSemiLeptonic 9.6;TTToSemiLeptonic_Vcb 12.1;TTToSemiLeptonic_bbDPS 10.1;TTWJetsToLNu 26.9
TTWJetsToQQ 12.6;TTZToLLNuNu 19.5;TTZToQQ 12.1;TTbb_4f 13.6;TWZ 20.5;WJetsToLNu_0J 0.002;WJetsToLNu_1J 0.11;WJetsToLNu_2J 1.9
WJetsToQQ 0.03;WWTo1L1Nu2Q 3.0;WW 0.83;WZTo2Q2L 4.7;WZ 0.72;ZJetsToQQ 0.04;ZZ 0.58;ttHToNonbb 16.4;ttHToTauTau 18.5;SingleMuon 0.6
SingleElectron 1.0;EGamma 1.0""".strip().replace(";", "\n").splitlines())}
SKIMMED = 2.7
# With a skim, the early cuts (A_skim.py) decide the time: an event that fails them costs READ of a full one, an event in
# the final file EARLY full ones, as they also pass some others (15.4% against 12.7% in ttW). Batch tests, 27 Dec 2026.
READ, EARLY = 0.07, 2.1
OTHER_PATHS = {"2016APV": -19, "2016noAPV": -19, "2018": -7}   # HLT paths of the slim MC, relative to 2017
WIDTH = 100
SLOW_NODES = ["b9p18p8103.cern.ch", "b9p17p4257.cern.ch", "b9g34p3712.cern.ch"]   # batch nodes where jobs were much slower than elsewhere, 27 and 28 Dec 2026
PRIORITY_HALFLIFE = 24  # h, from the configuration on lxplus
TAILS = 10             # with more running jobs than this, -status does not read their live logs
# Automatic split of a batch run, see split_size().
JOBS_AT_ONCE = 400     # jobs expected to run together if condor_status does not tell the free cores
MAX_AT_ONCE = 3000     # and at most; the scheduler of one lxplus user runs about 9000 jobs for everybody
WAIT = 200             # s from the submission to the start of the first jobs, 90 to 200 measured
# The site that holds the MiniAOD is the bottleneck: on 27 Dec 2026, 200 jobs that opened 6 files
# within 10 s made CIEMAT fail (98 jobs lost); 43 jobs were no problem.
READERS_PER_SITE = {"T1": 600, "T2": 300, "T2_ES_CIEMAT": 300}   # jobs that read from one site at the same time
# Sites that can be asked directly with /store/test/xrootd/<site>/store/..., tested on 27 Dec 2026.
DIRECT_SITES = """T1_DE_KIT T1_FR_CCIN2P3 T1_IT_CNAF T1_UK_RAL T1_US_FNAL T2_BE_IIHE T2_BR_SPRACE T2_CH_CERN T2_CH_CSCS
 T2_FR_GRIF T2_FR_IPHC T2_IT_Bari T2_IT_Legnaro T2_RU_JINR T2_UK_London_IC T2_UK_SGrid_RALPP
 T2_US_Nebraska T2_US_Vanderbilt""".split()   # Florida did not open files (28 Dec), Wisconsin refuses the xrootd client of CMSSW, Pisa is slow or does not answer, DESY is slow
MAX_TOGETHER = 5000    # jobs of all runs together, when -status raises the number of jobs at once
JOBS_PER_FILE = 20     # jobs that read the same MiniAOD file there
OPENS_PER_S = 1.0      # the first jobs open their input spread over this rate at each site, at most MAX_DELAY
MAX_DELAY = 300        # s; only for the jobs of the first wave, later ones start one by one
MIN_PART = 1000        # events: below this a job mostly unpacks and loads the model
MAX_JOBS = 2500        # files are not split further when a run has this many jobs
MAX_SUBMIT = 10000     # jobs per run: more log files do not fit in one AFS folder
START_UP = 180         # s per batch job: unpack the release, open the input, load conditions and the ParT model, copy
SPEED_SLOW = 3.5       # events/s on the slow batch nodes, which decide when the last job ends

# Conditions and eras: identical to Youpeng's scripts/run-{mc,data}-<year>.sh
# (branch dev-part-UL-ttH of hss-nano).
YEARS = {
    "2016APV":  dict(campaign="RunIISummer20UL16MiniAODAPVv2", era="Run2_2016_HIPM",
                     mc="106X_mcRun2_asymptotic_preVFP_v11", data="106X_dataRun2_v35"),
    "2016noAPV": dict(campaign="RunIISummer20UL16MiniAODv2", era="Run2_2016",
                     mc="106X_mcRun2_asymptotic_v17", data="106X_dataRun2_v35"),
    "2017":     dict(campaign="RunIISummer20UL17MiniAODv2", era="Run2_2017",
                     mc="106X_mc2017_realistic_v9", data="106X_dataRun2_v35"),
    "2018":     dict(campaign="RunIISummer20UL18MiniAODv2", era="Run2_2018",
                     mc="106X_upgrade2018_realistic_v16_L1v1", data="106X_dataRun2_v35"),
}
YEARS.update(run3.YEARS)
KEPT.update(run3.KEPT)
Software = collections.namedtuple("Software", "release arch container area")


def is_run3(year):
    return bool(year) and int(year[:4]) > 2018


def software(year):
    """Release, architecture, container, and folder of the built release for this period. None (-status) is Run 2."""
    if is_run3(year):
        return Software(run3.RELEASE, run3.ARCH, run3.CONTAINER, run3.AREA)
    return Software(RELEASE, ARCH, CONTAINER, RELEASE)


def preselect(year):
    return run3.PRESELECT if is_run3(year) else PRESELECT


def run_name(processed):
    """Run2017B. Era I of 2024 has two datasets with different runs; the second one is Run2024I_v2."""
    return processed.split("-", 1)[0] + ("_v2" if re.search(r"NANOv\d+_v2-", processed) else "")


# Added to the top of the cmsRun configuration by -part_scores all: store every
# GloParT v2 output instead of the selected 37. The NanoTuples code is not modified.
ALL_SCORES = """
import PhysicsTools.NanoTuples.hwwTagger.pfMassDecorrelatedInclParticleTransformerV2_cff as _gpt
_gpt._pfMassDecorrelatedInclParticleTransformerV2JetTagsAllSelected = _gpt._pfMassDecorrelatedInclParticleTransformerV2JetTagsAll
"""

WORKER = r"""#!/bin/bash
# usage: worker.sh <config.py> <input> <first event> <events, -1 = all> <output> <threads> [<merged file> <its events>]
#        worker.sh merge <piece> <merged file> <its events> <input>
# With <merged file>, the output is one piece of it. The job that finishes the last piece merges them.
set -e
if [ "$1" = merge ]; then
    CFG=""; OUTPUT=$2; FINAL=$3; FINALEVENTS=$4; INPUT=$5
else
    CFG=$1; INPUT=$2; SKIP=$3; NEV=$4; OUTPUT=$5; NTHR=$6; FINAL=$7; FINALEVENTS=$8
fi
if [ "$IN_EL7" != "1" ]; then
    export IN_EL7=1
    exec @CONTAINER@ --command-to-run /bin/bash "$0" "$@"
fi
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=@ARCH@
WORK=$(mktemp -d "${TMPDIR:-/tmp}/A1_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
[ -z "$CFG" ] || CFG=$(readlink -f "$CFG")
if [ -n "$SANDBOX" ]; then
    cd "$WORK" && xrdcp -s "$SANDBOX" sandbox.tgz && tar xzf sandbox.tgz && rm sandbox.tgz
    cd @RELEASE@/src && scramv1 b ProjectRename > /dev/null
else
    cd "@CMSSW@/src"
fi
eval "$(scramv1 runtime -sh)"
cd "$WORK"
cat > pieces.py <<'PY'
@PIECES@
PY
@FINAL_SKIM@
export A1_YEAR=@YEAR@
export A1_DATASET=$(echo "$INPUT" | sed 's#.*/store/[^/]*/[^/]*/\([^/]*\)/.*#\1#')   # primary dataset
if [ -n "$CFG" ] && [ -n "$FINAL" ] && [ -z "$A1_REDO" ] && python pieces.py done "$FINAL" "$FINALEVENTS" 2> /dev/null; then
    echo "exists already: $FINAL"   # made by this job, but the batch system lost it at its end and started it again
    exit
fi
if [ -n "$FINAL" ] && python pieces.py have "$OUTPUT"; then
    python pieces.py merge "$OUTPUT" "$FINAL" "$FINALEVENTS"   # made by an earlier try of this job
    exit
fi
[ -n "$CFG" ] || { echo "piece missing: $OUTPUT"; exit 1; }
[ "${A1_PROC:-1}" -ge "${A1_FIRST:-0}" ] || sleep $((RANDOM % (A1_DELAY + 1)))   # only the first wave
echo "host $(hostname)  release $CMSSW_BASE  input $INPUT  first $SKIP  events $NEV"
START=$(date +%s)
A1_INPUT="$INPUT" A1_SKIP="$SKIP" A1_NEV="$NEV" A1_THREADS="$NTHR" python -c '
import os, random, re, resource, subprocess, sys, time
for left in (4, 3, 2, 1, 0):
    if left == 3:   # the chosen site does not deliver: take any site
        os.environ["A1_INPUT"] = re.sub("/store/test/xrootd/[^/]+", "", os.environ["A1_INPUT"])
    code = subprocess.call(sys.argv[1:])
    if code not in (84, 85) or not left:   # 84, 85: the input file cannot be opened or read
        break
    print("input not readable, waiting for another try")
    sys.stdout.flush()
    time.sleep(random.randint(30, 150))
print("peak memory: %.0f MB" % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0))
sys.exit(code if code >= 0 else 128 - code)
' cmsRun -j fjr.xml "$CFG"
echo "cmsRun wall time: $(( $(date +%s) - START )) s"
if [ -n "@TRIM@" ]; then
    cat > variables.py <<'PY'
@VARIABLES@
PY
    python variables.py nano.root slim.root @TRIM@
    mv slim.root nano.root
fi
if [ -f all_events.root ]; then
    cat > skim.py <<'PY'
@SKIM@
PY
    python skim.py nano.root all_events.root
fi
python - <<'PY'
import ROOT
f = ROOT.TFile.Open("nano.root")
assert f and not f.IsZombie() and not f.TestBit(ROOT.TFile.kRecovered), "bad output file"
t, read = f.Get("Events"), f.Get("allEvents")
print("output: %d events, %d kept, %d branches, %.2f kB/event" % (
    read.GetBinContent(1) if read else t.GetEntries(), t.GetEntries(), t.GetListOfBranches().GetEntries(), f.GetSize() / 1e3 / max(1, t.GetEntries())))
PY
python pieces.py put nano.root "$OUTPUT"
echo "written: $OUTPUT"
[ -z "$FINAL" ] || python pieces.py merge "$OUTPUT" "$FINAL" "$FINALEVENTS"
"""

# Part of the worker, python 2 and 3: store a file, and merge the pieces of one Nano file.
PIECES = r"""
import os, re, subprocess, sys, time

# haddnano.py of the release; it is not marked executable on cvmfs, so python has to run it.
HADDNANO = os.path.join(os.environ["CMSSW_RELEASE_BASE"], "bin", os.environ["SCRAM_ARCH"], "haddnano.py")

def split(path):
    m = re.match(r"(root://[^/]+)/(/.*)", path)
    return m.groups() if m else (None, path)

def quiet(*cmd):
    with open(os.devnull, "w") as null:
        return subprocess.call(cmd, stdout=null, stderr=null) == 0

def exists(path):
    server, name = split(path)
    return quiet("xrdfs", server, "stat", name) if server else os.path.exists(name)

def size(path):
    server, name = split(path)
    p = subprocess.Popen(["xrdfs", server, "stat", name], stdout=subprocess.PIPE)
    m = re.search(r"Size:\s+(\d+)", p.communicate()[0].decode())
    return int(m.group(1)) if m else -1

def move(a, b):
    server, name = split(a)
    if server:
        return quiet("xrdfs", server, "mv", name, split(b)[1])
    try:
        os.rename(a, b)
        return True
    except OSError:
        return False

def remove(path):
    server, name = split(path)
    return quiet("xrdfs", server, "rm", name) if server else quiet("rm", "-f", name)

def put(local, path):
    # Under its final name a file is always complete, because it is renamed after the copy.
    server, name = split(path)
    if server and "cern.ch" in server:
        subprocess.check_call(["xrdcp", "-s", "-f", "-p", "--cksum", "adler32", local, path + ".part"])
    elif server:   # other sites do not know all options: check the size instead
        for left in (2, 1, 0):
            if subprocess.call(["xrdcp", "-s", "-f", local, path + ".part"]) == 0 and size(path + ".part") == os.path.getsize(local):
                break
            if not left:
                sys.exit("cannot copy to %s" % path)
            time.sleep(60)
    else:
        quiet("mkdir", "-p", os.path.dirname(name))
        subprocess.check_call(["cp", local, name + ".part"])
    replace(path + ".part", path)

def replace(a, b):
    if not move(a, b):
        remove(b)
        if not move(a, b):
            sys.exit("cannot rename %s to %s" % (a, b))

def count(path):
    # events in the file, events read (more, if A1 skims), and generated events in its Runs tree (0 for data)
    import ROOT
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % path)
    runs, generated = f.Get("Runs"), 0
    if runs.GetBranch("genEventCount"):
        for entry in runs:
            generated += entry.genEventCount
    kept, read = f.Get("Events").GetEntries(), f.Get("allEvents")
    return kept, int(read.GetBinContent(1)) if read else kept, generated

def take_out_configuration(files):
    # ParameterSets, 2.4 MB, is the cmsRun configuration. haddnano.py would keep one per piece.
    import ROOT
    for name in files:
        f = ROOT.TFile.Open(name, "UPDATE")
        for item in ("ParameterSets", "tag", "untagged"):   # the release label has either name; haddnano.py stops if they mix
            f.Delete(item + ";*")
        f.Close()

def put_configuration(source, target):
    import ROOT
    fin = ROOT.TFile.Open(source)
    tree, label = fin.Get("ParameterSets"), fin.Get("untagged") or fin.Get("tag")
    fout = ROOT.TFile.Open(target, "UPDATE")
    if tree:
        tree.CloneTree(-1, "fast").Write()
    if label:
        label.Write("untagged")
    fout.Close()
    del tree, label   # before their file is closed
    fin.Close()

def merge(piece, final, events):
    stem, total = re.match(r"(.*)_\d+_of_(\d+)\.root$", piece).groups()
    pieces = ["%s_%d_of_%s.root" % (stem, n, total) for n in range(1, int(total) + 1)]
    skim = os.path.exists("skim_core.py")
    if len(pieces) == 1 and not skim and split(piece)[0] == split(final)[0]:
        replace(piece, final)
        print("merged: %s (1 piece)" % final)
        return
    if not all(exists(p) for p in pieces):
        print("other pieces of this file are still missing")
        return
    # Only one job can rename the first piece, and that job does the merging.
    lock = pieces[0] + ".merging"
    if not move(pieces[0], lock):
        print("another job merges this file")
        return
    try:
        local = []
        for n, p in enumerate([lock] + pieces[1:]):
            local.append("piece_%d.root" % n)
            subprocess.check_call(["xrdcp", "-s", "-f", p, local[-1]] if split(p)[0] else ["cp", p, local[-1]])
        parts = [count(p) for p in local]
        order = sorted(range(len(local)), key=lambda n: parts[n][0] == 0)   # haddnano.py takes the variables of
        local = [local[n] for n in order]                                    # the first file: it must have events
        subprocess.check_call(["cp", local[0], "first.root"])
        take_out_configuration(local)
        with open("merge.log", "w") as log:
            code = subprocess.call([sys.executable, HADDNANO, "merged.root"] + local, stdout=log, stderr=subprocess.STDOUT)
        if code != 0:
            sys.exit("haddnano.py failed:\n" + open("merge.log").read()[-3000:])
        put_configuration("first.root", "merged.root")
        found, wanted = count("merged.root"), tuple(map(sum, zip(*parts)))
        if found != wanted or found[1] != events:
            sys.exit("merged file has (events, read, generated) %s, pieces %s, expected %d events" % (found, wanted, events))
        if skim and found[0]:   # not if no event has a lepton: the file is empty already. Step B's first cut; the sums of weights stay those of all events
            sys.path.insert(0, os.getcwd())
            import skim_core
            skim_core.skim("merged.root", "skimmed.root", {"needed": "needed.txt", "dataset": os.environ["A1_DATASET"],
                                                              "year": os.environ["A1_YEAR"]})
            left = count("skimmed.root")
            if left[1:] != found[1:]:
                sys.exit("skimmed file has (events, read, generated) %s, before %s" % (left, found))
            print("skim: %d of %d events kept in the final file" % (left[0], events))
            os.rename("skimmed.root", "merged.root")
        put("merged.root", final)
    except BaseException:
        move(lock, pieces[0])
        raise
    for p in [lock] + pieces[1:]:
        remove(p)
    print("merged: %s (%s pieces, %d events)" % (final, total, events))

if sys.argv[1] == "have":
    sys.exit(0 if exists(sys.argv[2]) else 1)
elif sys.argv[1] == "done":
    sys.exit(0 if exists(sys.argv[2]) and count(sys.argv[2])[1] == int(sys.argv[3]) else 1)
elif sys.argv[1] == "put":
    put(sys.argv[2], sys.argv[3])
else:
    merge(sys.argv[2], sys.argv[3], int(sys.argv[4]))
"""

# Read by cmsRun: input, first event and number of events come from the worker, so that
# one configuration serves all tasks. With no A1_INPUT (CRAB) the source is left alone.
OVERRIDES = """
import os as _os
if 'A1_INPUT' in _os.environ:
    process.source.fileNames = cms.untracked.vstring(_os.environ['A1_INPUT'])
    process.source.skipEvents = cms.untracked.uint32(int(_os.environ['A1_SKIP']))
    process.maxEvents.input = cms.untracked.int32(int(_os.environ['A1_NEV']))
    process.options.numberOfThreads = cms.untracked.uint32(int(_os.environ['A1_THREADS']))
    process.options.numberOfStreams = cms.untracked.uint32(0)
    process.MessageLogger.cerr.FwkReport.reportEvery = int(_os.environ.get('A1_REPORT', '1000'))
    # Fetch the input in large blocks to the local disk instead of many small reads: 35-40% less time in batch jobs.
    process.add_(cms.Service('SiteLocalConfigService', overrideSourceCacheHintDir=cms.untracked.string('lazy-download')))
    # Each kind of warning at most 10 times: the logs are on AFS. The progress (FwkReport) has its own limit.
    process.MessageLogger.cerr.default.limit = 10
"""


def hms(seconds):
    s = int(round(seconds))
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


def words(seconds):
    s = int(round(seconds))
    if s < 60:
        return "%d sec" % s
    if s < 3600:
        return "%d min %d sec" % (s // 60, s % 60)
    return "%d h %d min" % (s // 3600, s // 60 % 60)


def events_text(n):
    return "%.2fM" % (n / 1e6) if n >= 1e6 else "%d" % n


def link_output(outdir, name):
    """Link the output folder on EOS next to the scripts; AFS is too small for the files."""
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if os.path.islink(link) and os.readlink(link) != outdir:
        os.remove(link)   # an older output folder
    if not os.path.lexists(link):
        os.makedirs(outdir, exist_ok=True)
        os.symlink(outdir, link)


def near(path):
    """The path relative to the current folder if it is inside it."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def table_lines(rows):
    """Rows of (label, value); a value that is a list takes several lines."""
    lines = []
    for label, value in rows:
        for i, line in enumerate(value if isinstance(value, list) else [value]):
            lines.append(" %-15s | %s" % ("" if i else label, line))
    return lines


def table(rows):
    print("\n".join(table_lines(rows)), flush=True)


def bar(fraction, width):
    return "[%s]" % ("|" * int(width * fraction)).ljust(width, "-")


def banner(text):
    return (" %s " % text).center(WIDTH, "-")


def rule(name, text=""):
    print(("--[%s]" % name + "-" * 12 + (" %s " % text if text else "")).ljust(WIDTH, "-"), flush=True)


class Steps:
    """Steps with a timer, one row each: 'Write the cmsRun configuration: A1_jobs/... (0:00:04)'."""

    def __init__(self):
        self.start = self.t0 = time.time()

    def begin(self, text):
        self.t0 = time.time()
        print("%s: " % text, end="", flush=True)

    def done(self, text="done"):
        print("%s (%s)" % (text, hms(time.time() - self.t0)), flush=True)


def run_quiet(cmd, log, **kw):
    """Run a command with its output in a log file; show the end of the log if it fails."""
    with open(log, "a") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw).returncode
    if code != 0:
        fail_with_log(code, log)


def fail_with_log(code, log):
    with open(log, errors="replace") as f:
        tail = [l for l in f.read().splitlines() if not l.startswith("Begin processing")][-30:]
    sys.exit("\nFAILED with exit code %d. End of %s:\n  %s" % (code, log, "\n  ".join(tail)))


def run_with_bar(cmd, total, log, env, label):
    """Run one task, keep its full output in the log and draw a progress bar from it, in one row."""
    tty = sys.stdout.isatty()
    columns = shutil.get_terminal_size((WIDTH, 24)).columns
    lines = queue.Queue()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                         errors="replace", env=env)

    def reader():
        for line in p.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    start, first, done, shown, info, ended = time.time(), None, 0, -1, {}, False
    with open(log, "w") as f:
        while not ended:
            try:
                line = lines.get(timeout=1)
                while line is not None:
                    f.write(line)
                    m = re.match(r"Begin processing the (\d+)\w\w record", line)
                    if m:
                        first = first or time.time()
                        done = max(done, int(m.group(1)))
                    m = re.match(r"output: (\d+) events, (\d+) kept, (\d+) branches, ([\d.]+) kB/event", line)
                    if m:
                        info = {"events": int(m.group(1)), "kept": int(m.group(2)), "branches": int(m.group(3)),
                                "kB": float(m.group(4))}
                        done = total
                    line = lines.get_nowait()
                ended = True
            except queue.Empty:
                pass
            now, frac = time.time(), min(1.0, done / float(max(1, total)))
            if first is None:
                text = "starting cmsRun (loads conditions and the ParT model)   elapsed %s" % hms(now - start)
            else:
                rate = done / max(1e-3, now - first) if now - first > 5 else 0
                left = hms((total - done) / rate) if rate else "-:--:--"
                text = "%3.0f%%  %d/%d  %.1f ev/s  elapsed %s  left %s" % (
                    100 * frac, done, total, rate, hms(now - start), left)
                n = max(10, min(30, columns - len(text) - len(label) - 5))
                text = "%s %s" % (bar(frac, n), text)
            if tty:
                print("\r" + (label + " " + text)[:columns - 1].ljust(columns - 1), end="", flush=True)
            elif first is not None and int(10 * frac) > shown:
                shown = int(10 * frac)
                print(("\n" if shown == 0 else "") + label + " " + text, flush=True)
    code = p.wait()
    if tty:
        print()
    if code != 0:
        fail_with_log(code, log)
    info["seconds"] = time.time() - start
    return info


def das(query):
    exe = shutil.which("dasgoclient") or "/cvmfs/cms.cern.ch/common/dasgoclient"
    p = subprocess.run([exe, "-query", query, "-json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=600)
    if p.returncode != 0:
        sys.exit("\nDAS failed for '%s': %s" % (query, p.stderr.strip()[:300]))
    return json.loads(p.stdout or "[]")


def pick_dataset(text, year):
    """Return the one dataset meant by text: a full DAS name or a primary dataset name."""
    if text.startswith("/"):
        return text
    found = sorted({d["name"] for r in das("dataset=/%s/%s-%s*/MINIAODSIM" % (text, YEARS[year]["campaign"], YEARS[year]["mc"].split("_")[0]))
                    for d in r.get("dataset", []) if d.get("name")})
    if len(found) != 1:
        sys.exit("\n%d datasets match '%s'; give the full name:\n  %s" % (len(found), text, "\n  ".join(found)))
    return found[0]


def list_files(dataset):
    files = {}
    for rec in das("file dataset=%s" % dataset):
        for f in rec.get("file", []):
            if f.get("nevents") and f.get("is_file_valid", 1):
                files[f["name"]] = {"name": f["name"], "events": f["nevents"], "size": f.get("size", 0)}
    if not files:
        sys.exit("\nDAS returned no files for %s" % dataset)
    return [files[k] for k in sorted(files)]


def list_sites(dataset):
    """Sites with files on disk: [(name, number of files, has all files)], full copies first."""
    sites = {}
    for rec in das("site dataset=%s" % dataset):
        for x in rec.get("site", []):
            if x.get("kind", "").lower() == "disk" and x.get("name") and x.get("nfiles"):
                sites[x["name"]] = (x["nfiles"], x["nfiles"] == x.get("total_files"))
    return sorted(((k, n, full) for k, (n, full) in sites.items()), key=lambda x: (not x[2], -x[1], x[0]))


def short_name(primary):
    """TTToSemiLeptonic_Vcb_TuneCP5_13TeV-powheg-pythia8 -> TTToSemiLeptonic_Vcb.
    Tune variations (TuneCP5up, ...) stay in the name."""
    return re.sub(r"(_TuneCP5(?=[_-])|_13TeV).*", "", primary)


def file_ids(files):
    """Short identifier of each MiniAOD file: the first 8 characters of its unique name, or the
    whole name if two files of the sample start with the same 8."""
    stems = {f["name"]: os.path.basename(f["name"])[:-len(".root")] for f in files}
    count = collections.Counter(x[:8] for x in stems.values())
    return {k: x[:8] if count[x[:8]] == 1 else x for k, x in stems.items()}


def read_samples(path):
    """Samples to produce: one per line, primary dataset name or full DAS name. The text after # is
    a comment, so a line that starts with # is skipped."""
    with open(path) as f:
        names = [re.sub(r"\s+[\d.]+\s*%$", "", line.split("#")[0].strip()) for line in f]   # the part is read by part_of
    names = [n for n in names if n]
    twice = [n for n, k in collections.Counter(names).items() if k > 1]
    if twice or not names:
        sys.exit("\n%s: %s" % (path, "listed twice: " + ", ".join(twice) if twice else "all samples are commented out"))
    return names


def part_of(dataset, listed):
    """Part of the MC sample that is produced: 0.2 for a line  /.../.../MINIAODSIM  20%  in the list of samples, else 1.0. The sums of
    weights are those of the events used, so the normalisation follows by itself."""
    if not os.path.exists(listed):
        return 1.0
    with open(listed) as f:
        found = re.search(r"^[#\s]*%s[ \t]+([\d.]+)[ \t]*%%" % re.escape(dataset), f.read(), re.M)
    if not found:
        return 1.0
    part = float(found.group(1)) / 100
    if not 0 < part <= 1 or dataset.endswith("/MINIAOD"):
        sys.exit("\n%s: %s%% is not possible for %s (data: only whole datasets)" % (listed, found.group(1), dataset))
    return part


def period(processed, is_data):
    """The key of YEARS that a dataset belongs to. In data, HIPM in the name means 2016 APV."""
    if not is_data:
        return next((y for y in YEARS if YEARS[y]["campaign"] == processed.split("-")[0]), None)
    m = re.match(r"Run(201[678]|202\d)", processed)
    if not m:
        return None
    return m.group(1) if m.group(1) != "2016" else "2016APV" if "HIPM" in processed else "2016noAPV"


def known_names(listed):
    """{short name, as in the names of the Nano files: [primary dataset names]} of the samples in this file, also those after a #"""
    known = {}
    with open(listed) as f:
        text = f.read()
        for name in re.findall(r"^[#\s]*([/\w-]+Tune[/\w-]+|/\w+/Run\d+[/\w-]+)", text, re.M):
            run = re.match(r"/(\w+)/(Run\d+\w[^/]*)", name)   # data: SingleMuon_Run2017B
            known.setdefault("%s_%s" % (run.group(1), run_name(run.group(2))) if run else short_name(
                name.split("/")[1] if name.startswith("/") else name), []).append(name)
    for word, several in known.items():   # versions of one sample: the one without a # counts
        active = [x for x in several if re.search(r"^\s*%s(\s|$)" % re.escape(x), text, re.M)]
        known[word] = active if len(active) == 1 else several
    return known


def full_names(words, listed):
    """Primary dataset names for the names given with -sample: short names of the samples in the file listed,
    or full names, separated by commas or spaces."""
    known, names = known_names(listed), []
    for word in re.split(r"[\s,\[\]]+", " ".join(words)):
        if not word:
            continue
        starts = [x for x in known if x.startswith(word)]
        if word not in known and len(starts) == 1:   # the start of a name is enough if only one sample has it
            word = starts[0]
        if word in known and len(known[word]) == 1:
            names += known[word]
        elif any(x.startswith(word + "_Run") for x in known):   # data: all runs of SingleMuon
            names += [y for x in known if x.startswith(word + "_Run") for y in known[x]]
        elif word.startswith("/") or "Tune" in word:
            names.append(word)
        else:
            near_ones = known.get(word) or starts or difflib.get_close_matches(word, known, 5, 0.5) or sorted(known)
            sys.exit("\n%s: %s. Nothing was started. Possible names:\n  %s" % (
                word, "several samples have this name" if word in known else "several samples start with this" if starts else "no such sample in %s" % near(listed),
                "\n  ".join(near_ones)))
    if len(set(names)) < len(names) or not names:
        sys.exit("\n-sample: a sample is given twice" if names else "\n-sample: no name given")
    return names


def look_up(text, year, args):
    """What DAS knows about one sample, and where its Nano files go."""
    dataset = pick_dataset(text, year)
    every = list_files(dataset)
    files = [f for f in every if not args.file or args.file in f["name"]]
    if not files:
        sys.exit("\nno file of %s matches '%s'" % (dataset, args.file))
    primary, processed, tier = dataset.split("/")[1:]
    campaign, conditions = processed.split("-", 1)
    name, is_data = short_name(primary), tier == "MINIAOD"
    if period(processed, is_data) != year:   # it would run with the wrong conditions, without any error
        sys.exit("\n%s is not a sample of %s" % (dataset, year))
    if is_data:
        name += "_" + run_name(processed)
    extension = re.search(r"_ext\d+", processed)   # more events of the same process
    whole, part = every, part_of(dataset, args.samples)
    if part < 1:   # whole files on batch; CRAB takes the same number of events, to the end of a lumi section
        every = [f for f, _ in events_used(whole, math.ceil(part * sum(f["events"] for f in whole)))]
        files = [f for f in files if f in every]
    return {"dataset": dataset, "is_data": is_data, "primary": primary, "campaign": campaign, "conditions": conditions,
            "name": name + (extension.group(0) if extension else ""), "every": every, "files": files,
            "part": part, "das_events": sum(f["events"] for f in whole), "ids": file_ids(whole), "sites": list_sites(dataset),
            "outdir": os.path.join(IHEP % getpass.getuser() if args.store == "ihep" else args.outbase,
                                   "test/" + args.tag if args.tag else "", year, "Data" if is_data else "MC")}


def free_space(folder):
    """Free GB of the quota in the EOS area of this folder, None if it is not known."""
    home = re.match(r"/eos/(user/\w|cms/store/user)/\w+", folder)
    if not home:
        return None
    server = on_eos(home.group(0))[:-len(home.group(0)) - 1]
    try:
        p = subprocess.run(["eos", server, "quota", "-m", home.group(0)], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"\buid=%s .*\busedlogicalbytes=(\d+).*\bmaxlogicalbytes=(\d+)" % os.path.basename(home.group(0)), p.stdout)
    return (int(m.group(2)) - int(m.group(1))) / 1e9 if m else None


def no_longer_needed(outputs, args, year):
    """Those Nano files that are not made again if they are missing, because their trees or their skim are made
    and checked: the names, one per line, in A1_trees_done_<year>.txt (written by step B) and in
    A3_skim_done_<year>.txt (written by step A3). The names are added there before a Nano file is deleted."""
    names = []
    for book in ("A1_trees_done_%s.txt", "A3_skim_done_%s.txt"):
        path = os.path.join(os.path.dirname(args.workdir), book % year)
        if os.path.exists(path):
            with open(path) as f:
                names += [line.split("#")[0].strip() for line in f]
    return {x for x in outputs if os.path.basename(x) in names}


def kept_fraction(sample):
    """Fraction of the events that -skim stepB keeps; 20% if the sample is not known."""
    return KEPT.get(max((x for x in KEPT if sample.startswith(x)), key=len, default=None), 0.2)


def nano_gb(tasks, args):
    """Expected size of the final Nano files of these tasks."""
    per_event, per_file, _ = (run3.NANO if is_run3(getattr(args, "year", None)) else NANO)[args.variables, args.part_scores]
    files = len({t.get("final", t.get("output", t["lfn"])) for t in tasks})
    if args.skim != "stepB":
        return (per_event * sum(t["events"] for t in tasks) + per_file * files) / 1e6
    return ((run3.SKIMMED if is_run3(getattr(args, "year", None)) else SKIMMED) * sum(t["events"] * kept_fraction(t["sample"]) for t in tasks) + 100 * files) / 1e6


def event_cost(sample, args):
    """Time for one event of this sample, on average, relative to an event that is fully processed."""
    return 1.0 if args.skim == "none" else min(1.0, READ + EARLY * kept_fraction(sample))


def cost(tasks, args):
    """The tasks expressed in fully processed events."""
    return sum(t["events"] * event_cost(t["sample"], args) for t in tasks)


def one_block(missing, args):
    """The first of the missing Nano files (tasks of one file each) that together stay below -block GB."""
    size, n = 0, 0
    while n < min(len(missing), MAX_SUBMIT - MAX_JOBS):   # each file takes at least one job
        size += nano_gb(missing[n:n + 1], args)
        if args.block and size > args.block and n:
            break
        n += 1
    return missing[:n]


def in_queue(args):
    """Nano files that the batch jobs of earlier runs are still making, with their size still to come in GB."""
    busy = {}
    for log in glob.glob(os.path.join(args.workdir, "*_batch_*", "log", "*.log")):
        with open(os.path.join(os.path.dirname(os.path.dirname(log)), "tasks.json")) as f:
            info = json.load(f)
        tasks, left = info["tasks"], {}
        for t, j in zip(tasks, job_states(log, len(tasks))):
            if j["state"] not in ("DONE", "FAILED", "REMOVED"):
                left.setdefault(t.get("final", t["output"]), []).append(t)
        made_with = argparse.Namespace(**dict({"variables": "all", "part_scores": "all", "skim": "none"}, **info.get("options", {})))
        busy.update((name, nano_gb(p, made_with)) for name, p in left.items())
    return busy


def other_route(samples, args):
    """Names of the samples that are made or being made on the grid if this is a batch run, and the other way round:
    the two use different file names, so all events of such a sample would exist twice."""
    if args.where == "batch":
        import A_grid
        queued = {os.path.dirname(A_grid.on_disk(p, info)) + "/" + p["name"]
                  for _, info in A_grid.open_runs(args) for p in info["plans"] if p.get("task")}
        return [x["name"] for x in samples if glob.glob("%s/%s/*/*/%s_*.root" % (x["outdir"], x["primary"], x["name"])) or
                "%s/%s/%s" % (x["outdir"], x["primary"], x["name"]) in queued]
    queued = in_queue(args)
    return [x["name"] for x in samples if any(re.match(re.escape("%s/%s_" % (x["outdir"], x["name"])) + "[0-9A-Fa-f]{8}[_.]", f)
                                              for f in list(queued) + glob.glob("%s/%s_*.root" % (x["outdir"], x["name"])))]


def make_config(year, is_data, args, workdir):
    """Write the cmsRun configuration once, with cmsDriver.py inside the container of the release."""
    y, soft = YEARS[year], software(year)
    kind = "data" if is_data else "mc"
    cfg = os.path.join(workdir, "nano_%s_%s.py" % (kind, year))
    tier = "NANOAOD" if is_data else "NANOAODSIM"
    script = os.path.join(workdir, "make_config.sh")
    with open(script, "w") as f:
        f.write("""#!/bin/bash
set -e
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=%s
cd "%s/src"
eval "$(scramv1 runtime -sh)"
cd "%s"
%s""" % (soft.arch, args.cmssw, workdir, run3.driver(year, is_data, cfg) if is_run3(year) else """cmsDriver.py --%s -n -1 --no_exec --python_filename "%s" --eventcontent %s --datatier %s \\
  --conditions %s --step NANO --era %s,run2_nanoAOD_106Xv2 \\
  --customise PhysicsTools/NanoTuples/nanoTuples_cff.nanoTuples_customize%s \\
  --customise_commands 'process.source.duplicateCheckMode = cms.untracked.string("noDuplicateCheck")' \\
  --filein file:input.root --fileout file:nano.root
""" % (kind, cfg, tier, tier, y[kind], y["era"], "Data" if is_data else "MC")))
    run_quiet([soft.container, "--command-to-run", "/bin/bash", script], os.path.join(workdir, "make_config.log"))
    with open(cfg) as f:
        text = f.read()
    head = "import FWCore.ParameterSet.Config as cms\n"
    if text.count(head) != 1:
        sys.exit("\nunexpected cmsDriver output, cannot patch %s" % cfg)
    if is_run3(year):   # the variables are taken out after cmsRun
        extra = run3.HIDDEN + OVERRIDES
    else:
        if args.part_scores == "all":
            text = text.replace(head, head + ALL_SCORES)
        extra = OVERRIDES + (SLIM if args.variables == "slim" else "")
    with open(cfg, "w") as f:
        f.write(text + extra + (preselect(year) if args.skim != "none" else ""))
    return cfg


def readers_now(args):
    """Jobs of earlier runs that read from each site: {site: jobs}."""
    readers = collections.Counter()
    for log in glob.glob(os.path.join(args.workdir, "*_batch_*", "log", "*.log")):
        with open(os.path.join(os.path.dirname(os.path.dirname(log)), "tasks.json")) as f:
            info = json.load(f)
        left = [t for t, j in zip(info["tasks"], job_states(log, len(info["tasks"])))
                if j["state"] not in ("DONE", "FAILED", "REMOVED")]
        for t in left:   # older runs did not choose the site
            sites = [t["site"]] if "site" in t else info.get("sites", [])
            for site in sites:
                readers[site] += min(1.0, info.get("together", 300) / float(len(left))) / len(sites)
    return readers


def site_limit(site):
    return READERS_PER_SITE.get(site, READERS_PER_SITE["T1" if site.startswith("T1") else "T2"])


def raise_limits(runs):
    """The number of jobs at once is chosen when a run is submitted. When other runs have ended since then, give
    their places at the sites to the runs [(folder, log, tasks)] that still wait, first to the one with the most jobs
    left per running one. A site may go 15% over its limit, and one with < 5% of the jobs is not counted, or a
    single busy site would hold back a whole run. Returns lines."""
    waiting, room = [], {}
    for workdir, log, tasks in runs:
        cluster = os.path.basename(log)[:-len(".log")]
        left = [t for t, j in zip(tasks, job_states(log, len(tasks))) if j["state"] not in ("DONE", "FAILED", "REMOVED")]
        if not left or "site" not in left[0]:
            continue
        try:
            p = subprocess.run(["condor_q", "-factory", cluster, "-af", "JobMaterializeLimit"], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        now = int(p.stdout) if p.stdout.strip().isdigit() else len(left)
        share = {site: n / float(len(left)) for site, n in collections.Counter(t["site"] for t in left).items()}
        for site, part in share.items():
            room[site] = room.get(site, 1.15 * site_limit(site)) - part * min(now, len(left))
        if now < len(left):
            waiting.append((cluster, now, len(left), share))
    lines, free = [], MAX_TOGETHER - sum(min(now, left) for _, now, left, _ in waiting)
    for cluster, now, left, share in sorted(waiting, key=lambda w: -w[2] / float(max(w[1], 1))):
        more = int(min([left - now, free] + [room[site] / part for site, part in share.items() if part >= 0.05]))
        if more < 0.1 * now:
            continue
        p = subprocess.run(["condor_qedit", cluster, "JobMaterializeLimit", str(now + more)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        if p.returncode == 0:
            free -= more
            for site, part in share.items():
                room[site] -= part * more
            lines.append("Cluster %s: up to %d jobs at once now, %d before" % (cluster, now + more, now))
    return lines


def choose_sites(files, samples, readers):
    """({MiniAOD file: site}, jobs that may read together). files: tasks of one MiniAOD file each. The files
    are spread over the sites with a full copy, so that no site gets more jobs than READERS_PER_SITE,
    earlier runs included."""
    def room(site):
        return max(10.0, site_limit(site) - readers[site])

    copies = {}
    for x in samples:
        full = [name.replace("_Disk", "") for name, _, ok in x["sites"] if ok]
        copies[x["name"]] = [name for name in full if name in DIRECT_SITES] or full[:1] or ["T2_unknown"]
    load, chosen = collections.Counter(), {}
    for t in sorted(files, key=lambda t: (len(copies[t["sample"]]), -t["cost"])):   # those with few copies first
        site = min(copies[t["sample"]], key=lambda x: (load[x] + t["cost"]) / room(x))
        chosen[t["lfn"]] = site
        load[site] += t["cost"]
    total = float(sum(load.values()))
    return chosen, int(min(room(x) * total / n for x, n in load.items())) if total else 0


def mix_sites(tasks):
    """The tasks in an order in which every site is read all the time; the tasks of one file stay together."""
    count = collections.Counter(t["site"] for t in tasks)
    seen, place = collections.Counter(), {}
    for t in tasks:
        place.setdefault(t["lfn"], (seen[t["site"]] + 0.5) / count[t["site"]])
        seen[t["site"]] += 1
    return sorted(tasks, key=lambda t: place[t["lfn"]])


def jobs_at_once(threads, readers):
    """(jobs to run together, free cores now): a quarter of the free cores of the batch system, but not
    more than the grid sites can serve (readers)."""
    memory, free = MEMORY * threads, 0
    try:
        p = subprocess.run(["condor_status", "-const", 'SlotType=="Partitionable" && Cpus>=%d && Memory>=%d' % (
            threads, memory), "-af", "Cpus", "Memory"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            universal_newlines=True, timeout=30)
        for line in p.stdout.splitlines() if p.returncode == 0 else []:
            cores, mb = line.split()
            free += min(int(cores) // threads, int(mb) // memory)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        free = 0
    limit = min(MAX_AT_ONCE, max(50, readers))
    return (min(limit, max(50, free // 4)), free) if free else (min(limit, JOBS_AT_ONCE), None)


def start_delay(jobs, together, sites):
    """The first jobs open their input at a random time within this many seconds."""
    return int(min(MAX_DELAY, min(jobs, together) / OPENS_PER_S / max(1, sites)))


def split_size(events, together):
    """Events per batch job that finish a run of this many events first.
    With S jobs together, start-up time O per job, and speeds v (mean) and w (slow nodes), n events
    per job take about  (events/v + events/n*O)/S + n/w ; the minimum is at n = sqrt(events*O*w/S)."""
    best = (events * START_UP * SPEED_SLOW / together) ** 0.5
    return int(max(best, MIN_PART, -(-events // MAX_JOBS)))


def batch_minutes(events, jobs, longest, together, sites):
    """Estimated minutes from the submission to the end of the last job. events and longest (job): from cost()."""
    slowest = START_UP + longest / SPEED_SLOW + start_delay(jobs, together, sites)
    if jobs > together:
        slowest += (events / SPEED_BATCH + jobs * START_UP) / together
    return (WAIT + slowest) / 60


def events_used(files, limit):
    """[(file, events to use)] for the first limit events, None = all."""
    used, left = [], limit
    for f in files:
        used.append((f, f["events"] if left is None else min(f["events"], left)))
        if left is not None:
            left -= used[-1][1]
            if left <= 0:
                break
    return used


def make_tasks(sample, args, pieces, step, skip, chosen={}):
    """List of tasks (input, first event, events, output, final). maxevents = -1 means the whole file.
    There is one Nano file ("final") per MiniAOD file: <sample>_<file id>.root, or
    <sample>_<file id>_ev1-<last>.root if only part of its events is used, with _37scores or
    _allvars before .root for -part_scores selected or -variables all. Those in skip are left out. A batch run makes each in pieces of
    about step events (0 = one piece, never more than JOBS_PER_FILE),
    <final>_<n>_of_<pieces>.root in the folder pieces, and merges them."""
    tasks = []
    for f, total in events_used(sample["files"], args.events):
        name = "%s_%s%s%s" % (sample["name"], sample["ids"][f["name"]], "" if total == f["events"] else "_ev1-%d" % total,
                              ("" if args.part_scores == "all" else "_37scores") + ("" if args.variables == "slim" else "_allvars"))
        final = os.path.join(sample["outdir"], name + ".root")
        if final in skip:
            continue
        site = chosen.get(f["name"])
        address = REDIRECTOR + ("/store/test/xrootd/" + site if site in DIRECT_SITES else "") + f["name"]
        jobs = min(JOBS_PER_FILE, math.ceil(total / step)) if step else 1
        for n in range(jobs):
            first, end = total * n // jobs, total * (n + 1) // jobs
            tasks.append({"sample": sample["name"], "lfn": f["name"], "input": address, "site": site,
                          "first": first, "events": end - first,
                          "maxevents": -1 if end - first == f["events"] else end - first,
                          "output": os.path.join(pieces, "%s_%d_of_%d.root" % (name, n + 1, jobs))
                                    if args.where == "batch" else final,
                          "final": final, "final_events": total})
    return tasks


def finals(tasks):
    """{final Nano file: numbers of its tasks}"""
    groups = collections.OrderedDict()
    for n, t in enumerate(tasks):
        groups.setdefault(t.get("final", t["output"]), []).append(n)   # older runs have no "final"
    return groups


def other_outputs(tasks, outdir, sample, ids):
    """Nano files already in outdir from the same MiniAOD files but from another split of the events."""
    ours = {os.path.basename(x) for x in finals(tasks)}
    stems = {"%s_%s" % (sample, ids[t["lfn"]]) for t in tasks}
    ending = re.compile(r"(_ev\d+-\d+|_\d+(_of_\d+)?)?(_37scores)?(_allvars)?\.root$")
    return sorted(x for x in (os.listdir(outdir) if os.path.isdir(outdir) else [])
                  if x not in ours and ending.sub("", x) in stems)


def remote(path):
    """(server, path there) of a root:// address"""
    return re.match(r"(root://[^/]+)/(/.*)", path).groups()


def sizes(files):
    """{file: bytes} of those files that exist, on EOS at CERN or at another site"""
    found = {x: os.path.getsize(x) for x in files if not x.startswith("root://") and os.path.exists(x)}
    for folder in {os.path.dirname(x) for x in files if x.startswith("root://")}:
        server, name = remote(folder)
        p = subprocess.run(["xrdfs", server, "ls", "-l", name], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=300)
        if p.returncode != 0 and "3011" not in p.stderr and "o such file" not in p.stderr:   # not just a missing folder
            sys.exit("\nCannot list %s:\n%s" % (folder, p.stderr.strip()))
        there = {}
        for line in p.stdout.splitlines():
            m = re.match(r"-.*\s(\d+)\s.*?(\S+)$", line)   # the size is the last pure number; its place differs between versions
            if m:
                there[os.path.basename(m.group(2))] = int(m.group(1))
        found.update((x, there[os.path.basename(x)]) for x in files
                     if os.path.dirname(x) == folder and os.path.basename(x) in there)
    return found


def on_eos(path):
    for server, folder in AREAS.values():
        if path.startswith(folder.split("{")[0]):
            return server + "/" + path
    return path


def nano_folder(year):
    return NANO_FOLDER.get(year, "tt1lWcb/Nano")


def area(name, year):
    """The user's folder for the Nano files of this period in the EOS area cern or cms."""
    return AREAS[name][1].format(getpass.getuser()) + "/" + nano_folder(year)


def remove_old_packages(keep, release):
    """Remove packages of an earlier release that are over a day old and that no job in the queue needs."""
    old = [x for x in glob.glob(os.path.join(os.path.dirname(keep), release + "_*.tgz"))
           if x != keep and time.time() - os.path.getmtime(x) > 86400]
    if not old:
        return
    try:
        p = subprocess.run(["condor_q", "-af", "Environment", "Env"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return
    for x in old if p.returncode == 0 else []:
        if os.path.basename(x) not in p.stdout:
            os.remove(x)


def pack_release(args, workdir):
    """The built release as one file, which every batch job unpacks. The name contains a checksum
    of the names, sizes and times of its files, so a package is made only when the release changes."""
    digest = hashlib.sha256()
    for folder, dirs, names in os.walk(args.cmssw):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "tmp"))
        for name in sorted(names):
            if not name.endswith((".root", ".log", ".pyc")):
                path = os.path.join(folder, name)
                info = os.lstat(path)
                digest.update(("%s %d %d\n" % (os.path.relpath(path, args.cmssw), info.st_size, info.st_mtime)).encode())
    sandbox = os.path.join(args.tmp, "software", "%s_%s.tgz" % (software(args.year).release, digest.hexdigest()[:10]))
    remove_old_packages(sandbox, software(args.year).release)
    if os.path.exists(sandbox):
        return sandbox, False
    os.makedirs(os.path.dirname(sandbox), exist_ok=True)
    part = sandbox + ".part"
    run_quiet(["tar", "czf", part, "--exclude=.git", "--exclude=tmp", "--exclude=*.root", "--exclude=*.log",
               "-C", os.path.dirname(args.cmssw), os.path.basename(args.cmssw)], os.path.join(workdir, "sandbox.log"))
    os.rename(part, sandbox)
    return sandbox, True


def submit_batch(tasks, cfg, worker, args, workdir, steps, together):
    if not workdir.startswith("/afs/"):
        sys.exit("\nHTCondor at CERN needs its submit directory on AFS: use -workdir /afs/...")
    sandbox, new = pack_release(args, workdir)
    extra = ""
    if is_run3(args.year):   # the last layer of GloParT v3 goes with each job; from AFS, because the scheduler does not read EOS
        extra = ", " + shutil.copy(run3.LAYER, workdir)
    os.makedirs(os.path.join(workdir, "log"), exist_ok=True)
    with open(os.path.join(workdir, "tasks.txt"), "w") as f:
        for t in tasks:
            f.write("%s %d %d %s %s %d\n" % (t["input"], t["first"], t["maxevents"], on_eos(t["output"]),
                                             on_eos(t["final"]), t["final_events"]))
    for d in {os.path.dirname(t[k]) for t in tasks for k in ("output", "final")}:
        if not d.startswith("root://"):
            os.makedirs(d, exist_ok=True)
        elif subprocess.call(["xrdfs", remote(d)[0], "mkdir", "-p", remote(d)[1]]) != 0:
            sys.exit("\nCannot make the folder %s" % d)
    jdl = os.path.join(workdir, "A1.sub")
    # The names of the queue variables must not be HTCondor commands: "input" would be taken as
    # the standard input file, and the MiniAOD would be copied to the node before the job starts.
    with open(jdl, "w") as f:
        f.write("""universe = vanilla
executable = %s
arguments = %s $(minifile) $(firstevent) $(nevents) $(nanofile) %d $(mergedfile) $(mergedevents)
environment = "SANDBOX=%s A1_REPORT=%d A1_DELAY=%d A1_FIRST=%d A1_PROC=$(ProcId)%s"
transfer_input_files = %s
transfer_output_files = ""
should_transfer_files = YES
use_x509userproxy = true
x509userproxy = %s
MY.SendCredential = True
request_cpus = %d
request_memory = %d
rank = ifThenElse(isUndefined(HEPSPEC / TotalCpus), 0, HEPSPEC / TotalCpus)
requirements = %s
+MaxRuntime = %d
max_retries = 2
%soutput = log/$(ClusterId).$(ProcId).out
error = log/$(ClusterId).$(ProcId).err
log = log/$(ClusterId).log
queue minifile, firstevent, nevents, nanofile, mergedfile, mergedevents from tasks.txt
""" % (worker, os.path.basename(cfg), args.threads, on_eos(sandbox), max(200, max(t["events"] for t in tasks) // 50),
            start_delay(len(tasks), together, len({t["site"] for t in tasks})), together, " A1_REDO=1" if args.redo else "", cfg + extra, args.proxy,
            args.threads, MEMORY * args.threads,
            " && ".join(['(Machine != "%s")' % x for x in SLOW_NODES] + [
                '(isUndefined(MY.LastRemoteHost) || TARGET.Machine != split(MY.LastRemoteHost, "@")[1])']), args.hours * 3600,
            "max_materialize = %d\n" % together if len(tasks) > together else ""))
    steps.done("done, software package %s" % ("made" if new else "reused"))
    cluster = None
    if args.submit:
        p = subprocess.run(["condor_submit", "A1.sub"], cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        found = re.search(r"submitted to cluster (\d+)", p.stdout)
        if p.returncode != 0 or not found:
            sys.exit("condor_submit failed in %s:\n%s" % (workdir, p.stdout.strip()))
        cluster = found.group(1)
    rows = [("Status", "submitted to HTCondor, cluster %s; the output files come when the jobs end" % cluster if cluster else
             "only prepared, not submitted: no event is processed yet"),
            ("Job folder", near(workdir) + "/   (A1.sub, tasks.txt, log/)")]
    if cluster:
        rows += [("Follow", "python3 %s -status   (with  -watch 60  it stays open)" % near(
                    os.path.abspath(sys.argv[0]))),
                 ("Cancel", "condor_rm %s" % cluster)]
    else:
        rows += [("Submit", "(cd %s && condor_submit A1.sub)" % near(workdir))]
    return rows


def log_time(text):
    """Time in a HTCondor log: '2026-12-26 21:31:14' or, without the year, '12/26 21:31:14'."""
    if "/" in text:
        t = time.mktime(time.strptime("%d/%s" % (time.localtime().tm_year, text), "%Y/%m/%d %H:%M:%S"))
        return t if t < time.time() + 86400 else time.mktime(
            time.strptime("%d/%s" % (time.localtime().tm_year - 1, text), "%Y/%m/%d %H:%M:%S"))
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


def job_states(log, njobs):
    """State of each job from the HTCondor event log."""
    names = {"000": "IDLE", "001": "RUNNING", "004": "IDLE", "005": "ENDED", "007": "IDLE", "009": "REMOVED",
             "010": "SUSPENDED", "011": "RUNNING", "012": "HELD", "013": "IDLE"}
    jobs = [dict(state="IDLE", since=None, start=None, detail="", used=0) for _ in range(njobs)]
    if not os.path.exists(log):
        return jobs
    job = None
    with open(log, errors="replace") as f:
        for line in f:
            m = re.match(r"(\d{3}) \(\d+\.(\d+)\.\d+\) (\S+ \d\d:\d\d:\d\d)", line)
            if m:
                job = jobs[int(m.group(2))] if m.group(1) in names else None
                if job is not None:
                    if job["state"] == "RUNNING":   # time on a core until this event, also of tries that did not end well
                        job["used"] += max(0, log_time(m.group(3)) - job["since"])
                    job.update(state=names[m.group(1)], since=log_time(m.group(3)), detail="")
                    if m.group(1) == "001":
                        job["start"] = job["since"]
            elif job is not None and job["state"] == "HELD" and line.strip() and not job["detail"]:
                job["detail"] = line.strip()
            elif job is not None and job["state"] == "ENDED":
                m = re.search(r"termination \((?:return value|signal) (\d+)\)", line)
                if m:
                    ok = "Normal" in line and m.group(1) == "0"
                    job.update(state="DONE" if ok else "FAILED", detail="" if ok else line.strip())
    return jobs


def ask_condor(cluster, jobs):
    """Take the state of the jobs that are still in the queue from condor_q. Jobs that have ended
    leave the queue; their result stays the one of the event log."""
    names = {"1": "IDLE", "2": "RUNNING", "3": "REMOVED", "5": "HELD", "6": "RUNNING", "7": "SUSPENDED"}
    try:
        p = subprocess.run(["condor_q", cluster, "-af", "ProcId", "JobStatus", "EnteredCurrentStatus", "HoldReason"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    for line in p.stdout.splitlines() if p.returncode == 0 else []:
        proc, code, since, reason = (line.split(None, 3) + [""])[:4]
        if proc.isdigit() and since.isdigit() and int(proc) < len(jobs) and code in names:
            job = jobs[int(proc)]
            job.update(state=names[code], since=int(since), detail=reason if code == "5" else "")
            if code == "2":
                job["start"] = int(since)
    return p.returncode == 0


def cores_per_job(workdir):
    with open(os.path.join(workdir, "tasks.json")) as f:
        return json.load(f).get("options", {}).get("threads", 1)


def core_hours(jobs, cores):
    """Hours for which the jobs have held their cores; this is what the batch system counts."""
    seconds = sum(j["used"] + (time.time() - j["start"] if j["state"] == "RUNNING" and j["start"] else 0) for j in jobs)
    return cores * seconds / 3600.0


def batch_priority():
    """One row with the user's priority in the batch system, relative to the accounting group. condor_userprio
    does not answer from lxplus; the collector has the same numbers."""
    try:
        p = subprocess.run(["condor_status", "-any", "-constraint", 'MyType=="Accounting" && IsAccountingGroup==false',
                            "-af", "Name", "Priority", "PriorityFactor", "WeightedResourcesUsed", "Ceiling", "NegotiatorName"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=20)
        users = []
        for line in p.stdout.splitlines():
            x = line.split()
            if len(x) == 6 and "undefined" not in x:
                group, _, user = x[0].split("@")[0].rpartition(".")
                users.append((group, user, float(x[1]) / float(x[2]), float(x[3]), float(x[4]), x[5]))
        group, _, mine, cores, ceiling, scheduler = max((u for u in users if u[1] == getpass.getuser()), key=lambda u: u[3])
    except (OSError, ValueError, ZeroDivisionError, subprocess.TimeoutExpired):
        return []
    others = sorted(u[2] for u in users if (u[0], u[5]) == (group, scheduler) and u[1] != getpass.getuser() and u[3] > 0)
    if not others:
        return []
    median = (others[len(others) // 2] + others[(len(others) - 1) // 2]) / 2
    text = "%.2f x group median (below 1 = better than most)" % (mine / median)
    if mine < median < cores:   # the priority moves to the number of cores in use, halfway in PRIORITY_HALFLIFE
        text += ", ~%.0f h until 1 with %.0f cores" % (PRIORITY_HALFLIFE * math.log((cores - mine) / (cores - median), 2), cores)
    elif mine < median:
        text += ", stays below 1 with %.0f cores" % cores
    return table_lines([("Batch priority", text + ("; limited to %.0f cores" % ceiling if ceiling >= 0 else ""))])


def running_events(cluster, number):
    """Events that a running job has processed, from the end of its live log on the batch node."""
    try:
        p = subprocess.run(["condor_tail", "-stderr", "-maxbytes", "30000", "%s.%d" % (cluster, number)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.findall(r"Begin processing the (\d+)\w\w record", p.stdout.decode(errors="replace"))
    return int(found[-1]) - 1 if found else None


def progress(cluster, tasks, jobs):
    """Events processed by each running job: {job: events}, and whether they are estimates. To stay light
    on lxplus, the live logs are read only if few jobs run; else the speed of the ended jobs is used."""
    running = [n for n, j in enumerate(jobs) if j["state"] == "RUNNING"]
    if len(running) <= TAILS:
        return {n: running_events(cluster, n) or 0 for n in running}, False
    ended = [(t["events"], j["since"] - j["start"]) for t, j in zip(tasks, jobs) if j["state"] == "DONE" and j["start"]]
    seconds = sum(x for _, x in ended)
    speed = sum(x for x, _ in ended) / seconds if seconds else SPEED_BATCH
    clock = time.time()
    return {n: min((clock - jobs[n]["since"]) * speed, 0.99 * tasks[n]["events"]) for n in running}, True


def run_start(workdir, log):
    """When the A1 command of a batch run was started, or, if its jobs were submitted by hand
    later, when they were submitted."""
    with open(os.path.join(workdir, "tasks.json")) as f:
        info = json.load(f)
    if info["options"]["submit"]:   # runs made before "started" was stored: time in the folder name
        return info.get("started") or time.mktime(time.strptime(workdir[-15:], "%Y%m%d_%H%M%S"))
    with open(log) as f:
        return log_time(re.match(r"\S+ \S+ (\S+ \S+)", f.readline()).group(1))


def run_jobs(workdir, log, tasks):
    """job_states() of a run, where a removed job counts as done if this run has made its Nano file."""
    jobs = job_states(log, len(tasks))
    removed = [n for n, j in enumerate(jobs) if j["state"] == "REMOVED" and "final" in tasks[n]]
    start = run_start(workdir, log) if removed else 0
    for n in removed:
        path = tasks[n]["final"]
        if os.path.exists(path) and os.path.getmtime(path) > start:
            jobs[n]["state"] = "DONE"
    return jobs


def minutes_text(seconds):
    minutes = int(round(seconds / 60.0))
    return "%d min" % minutes if minutes < 60 else "%d h %02d min" % divmod(minutes, 60)


def share_of(part, whole):
    """Percentage without decimals; 0% and 100% only if it is exactly that."""
    percent = 100.0 * part / whole
    return "<1%" if 0 < percent < 1 else ">99%" if 99 < percent < 100 else "%.0f%%" % percent


def status_lines(workdir, log, tasks):
    cluster = os.path.basename(log)[:-len(".log")]
    jobs = run_jobs(workdir, log, tasks)
    answered = ask_condor(cluster, jobs)
    count = collections.Counter(j["state"] for j in jobs)
    done = sum(t["events"] for t, j in zip(tasks, jobs) if j["state"] == "DONE")
    total = sum(t["events"] for t in tasks)
    now, estimated = progress(cluster, tasks, jobs) if answered else ({}, False)
    done += sum(now.values())
    groups = finals(tasks)
    merged = sum(all(jobs[n]["state"] == "DONE" for n in x) for x in groups.values())
    ended = count["DONE"] + count["FAILED"] + count["REMOVED"] == len(tasks)
    names = sorted({t["sample"] for t in tasks if "sample" in t})
    what = "%s, %s" % (os.path.basename(workdir).split("_")[0], names[0] if len(names) == 1 else "%d samples" % len(names))
    top = [("%s[ Cluster %s   %s ]" % ("-" * 9, cluster, what)).ljust(WIDTH, "-")]
    if not answered:
        top.append(" condor_q does not answer: states from the job log")
    top += table_lines([
        (k.capitalize() + " jobs", "%*d/%d, %4s" % (len(str(len(tasks))), count[k], len(tasks), share_of(count[k], len(tasks))))
        for k in ("IDLE", "RUNNING", "DONE", "HELD", "SUSPENDED", "FAILED", "REMOVED") if count[k]])
    top += table_lines([("Core hours", "%.0f used" % core_hours(jobs, cores_per_job(workdir)))])
    lines = []
    for name in collections.OrderedDict((t.get("sample"), 0) for t in tasks):
        mine = [n for n, t in enumerate(tasks) if t.get("sample") == name]
        ready = [all(jobs[n]["state"] == "DONE" for n in x) for x in groups.values() if tasks[x[0]].get("sample") == name]
        events = sum(tasks[n]["events"] if jobs[n]["state"] == "DONE" else now.get(n, 0) for n in mine)
        states = collections.Counter(jobs[n]["state"] for n in mine)
        lines.append("%-44s %5.1f%%  %d/%d files  %s" % (
            name, 100.0 * events / sum(tasks[n]["events"] for n in mine), sum(ready), len(ready),
            "" if states["DONE"] == len(mine) else ", ".join("%d %s" % (k, x.lower()) for x, k in states.items() if x != "DONE")))
    if len(lines) > 1:
        top += table_lines([("Samples", lines)])
    lines = []
    for n, (t, j) in enumerate(zip(tasks, jobs)):
        if len(tasks) > 10 and j["state"] not in ("FAILED", "HELD"):
            continue
        text = "since " + time.strftime("%m/%d %H:%M:%S", time.localtime(j["since"])) if j["since"] else ""
        if j["state"] == "RUNNING":
            text = "since %s, %d min" % (time.strftime("%H:%M", time.localtime(j["since"])),
                                         (time.time() - j["since"]) / 60)
            if n in now:
                text += ", %.0f%%" % (100.0 * now[n] / t["events"])
        elif j["state"] == "DONE":
            text = "in %d min, " % round((j["since"] - (j["start"] or j["since"])) / 60.0) + (
                "%d events" % t["events"])
        lines.append("%-2d %-9s %s  %s" % (n, j["state"].lower(), text, os.path.basename(t["output"])))
        if j["detail"]:
            lines.append("    " + j["detail"][:160])
        if j["state"] == "FAILED":
            lines.append("    see " + near(os.path.join(workdir, "log", "%s.%d.err" % (cluster, n))))
    if lines:
        top += table_lines([("Each job" if len(tasks) <= 10 else "Problems", lines)])
    last_line = "%s%s" % ("~" if estimated else "", share_of(done, total))
    if "final" in tasks[0]:
        last_line += ", %d/%d files ready" % (merged, len(groups))
    if not ended:
        if os.path.exists(log):
            clock, first = time.time(), min([j["start"] for j in jobs if j["start"]] or [0])
            last_line += ", %s so far" % minutes_text(clock - run_start(workdir, log))
            if count["DONE"] >= 0.1 * len(tasks):   # before that, the speed says little
                left = (clock - first) * (total - done) / done
                last_line += ", ~%s left" % minutes_text(left) if left >= 90 else ", joining the last files"
        return top + table_lines([("Events", last_line)]), ended
    top += table_lines([("Events", last_line)])
    last = max(j["since"] for j in jobs)
    bottom = "at %s after %s" % (time.strftime("%H:%M:%S", time.localtime(last)), words(last - run_start(workdir, log)))
    return top + [("--[end]" + "-" * 6 + " %s " % bottom).ljust(WIDTH, "-")], ended


def show_status(runs, every, grid):
    """Print the state of the jobs of these runs [(folder, log, tasks)], after the lines of grid(), the CRAB runs; on a
    terminal, refresh it in place until all jobs have ended. Then merge what the jobs left unmerged."""
    priority = batch_priority() if runs else []   # asked once, not at every refresh
    done = []   # batch runs that have ended; those of CRAB may still be open

    def look():
        first, crab_ended = grid()
        views = [status_lines(*x) for x in runs]
        done[:] = [x for x, (_, ended) in zip(runs, views) if ended]
        return first + priority + [x for lines, _ in views for x in lines], crab_ended and all(ended for _, ended in views)

    def merge():
        for workdir, log, tasks in done:
            merge_leftovers(workdir, tasks)

    raised = raise_limits(runs)
    if raised:
        print("\n".join(raised))
    lines, ended = look()
    if not sys.stdout.isatty() or not every or ended:
        print("\n".join(lines))
        merge()
        return
    # Do not show typed keys: an Enter would move the cursor and leave copies of the table behind.
    keep = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    if keep:
        quiet = termios.tcgetattr(sys.stdin)
        quiet[3] &= ~termios.ECHO
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, quiet)
    height = 0
    try:
        while True:
            size = shutil.get_terminal_size((WIDTH, 24))
            view = [x[:size.columns - 1] for x in lines[:max(4, size.lines - 2)] + lines[max(4, size.lines - 2):][-1:]]
            print(("\033[%dA" % height if height else "") + "\n".join(x + "\033[K" for x in view) + "\033[J", flush=True)
            height = len(view)
            if ended:
                break
            time.sleep(every)
            lines, ended = look()
    except KeyboardInterrupt:
        print("\nView closed, the jobs continue. To see them again: python3 %s -status" % near(os.path.abspath(sys.argv[0])))
    finally:
        if keep:
            termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, keep)
    merge()


def merge_leftovers(workdir, tasks):
    """The last job of each Nano file merges its pieces. If that failed although all pieces are
    there, do it here, once all jobs have ended."""
    if "final" not in tasks[0]:
        return
    for final, group in finals(tasks).items():
        pieces = [tasks[n]["output"] for n in group]
        if os.path.exists(pieces[0] + ".merging") and not os.path.exists(pieces[0]):
            os.rename(pieces[0] + ".merging", pieces[0])
        if all(os.path.exists(x) for x in pieces):
            print("Merge %d pieces into %s: " % (len(pieces), os.path.basename(final)), end="", flush=True)
            run_quiet([software(os.path.basename(workdir).split("_")[0]).container, "--command-to-run", "/bin/bash", os.path.join(workdir, "worker.sh"), "merge",
                       pieces[0], final, str(tasks[group[0]]["final_events"]), tasks[group[0]]["input"]], os.path.join(workdir, "merge.log"))
            print("done", flush=True)
    try:
        os.rmdir(os.path.dirname(tasks[0]["output"]))   # only if it is empty
    except OSError:
        pass


def close_runs(args):
    """Remove the folders of the runs that have fully succeeded and keep one line for each in
    A1_runs.txt. Runs that failed, still run or were not submitted keep their folder."""
    book = os.path.join(os.path.dirname(args.workdir), "A1_runs.txt")
    for folder in sorted(glob.glob(os.path.join(args.workdir, "*_*_*_*"))):
        m = re.match(r"(\w+)_(local|batch)_(\d{8})_(\d{6})$", os.path.basename(folder))
        if not m or os.path.islink(folder) or not os.path.exists(os.path.join(folder, "tasks.json")):
            continue
        with open(os.path.join(folder, "tasks.json")) as f:
            info = json.load(f)
        tasks = info["tasks"]
        cluster, minutes, logs = "", "", []
        if m.group(2) == "batch":
            events = glob.glob(os.path.join(folder, "log", "*.log"))
            if len(events) != 1:
                continue
            cluster = os.path.basename(events[0])[:-len(".log")]
            jobs = run_jobs(folder, events[0], tasks)
            if any(j["state"] != "DONE" for j in jobs):
                continue
            times = [round((j["since"] - (j["start"] or j["since"])) / 60.0) for j in jobs]
            minutes = "%d jobs, %d-%d min/job, %s in total" % (len(jobs), min(times), max(times), words(
                max(j["since"] for j in jobs) - run_start(folder, events[0])))
            logs = glob.glob(os.path.join(folder, "log", "*.out"))
        else:
            logs = [os.path.join(folder, "task_%d.log" % i) for i in range(len(tasks))]
        text = ""
        for x in logs:
            if os.path.exists(x):
                with open(x, errors="replace") as f:
                    text += f.read()
        files = list(finals(tasks))
        if (m.group(2) == "local" and text.count("\nwritten: ") < len(tasks)) or len(sizes(files)) < len(files):
            continue
        peak = [int(x) for x in re.findall(r"peak memory: (\d+) MB", text)]
        size = sum(sizes(files).values()) / 1e6
        head = "" if os.path.exists(book) else "# Finished A1 runs: time, mode, cluster, sample, events, files, output size, time, memory, folder\n"
        with open(book, "a") as f:
            f.write(head + "  ".join(x for x in (
                "%s-%s-%s %s:%s" % (m.group(3)[:4], m.group(3)[4:6], m.group(3)[6:], m.group(4)[:2], m.group(4)[2:4]),
                m.group(2), cluster, info["dataset"], "%d events" % sum(t["events"] for t in tasks),
                "%d files" % len(files), "%.0f MB" % size, minutes, "peak %d MB" % max(peak) if peak else "",
                os.path.dirname(files[0])) if x) + "\n")
        shutil.rmtree(folder)


def open_batch_runs(args):
    """The batch runs with jobs in the queue, or with failed jobs whose Nano files are still missing,
    oldest first; if there is none, the last run: [(folder, log, tasks)]."""
    runs, show = [], []
    for log in glob.glob(os.path.join(args.workdir, "*_batch_*", "log", "*.log")):
        workdir = os.path.dirname(os.path.dirname(log))
        with open(os.path.join(workdir, "tasks.json")) as f:
            runs.append((workdir, log, json.load(f)["tasks"]))
    if not runs:
        sys.exit("No open batch run in %s; finished runs are in A1_runs.txt" % near(args.workdir))
    runs.sort(key=lambda x: int(os.path.basename(x[1])[:-len(".log")]))
    for run in runs:
        jobs = run_jobs(*run)
        failed = {t.get("final", t["output"]) for j, t in zip(jobs, run[2]) if j["state"] == "FAILED"}
        if any(j["state"] not in ("DONE", "FAILED", "REMOVED") for j in jobs) or len(sizes(failed)) < len(failed):
            show.append(run)
    return show or runs[-1:]


def lxplus_warning(events, limit=LXPLUS_EVENTS):
    """Text for a run of this many events in the terminal, None if all is fine: lxplus is shared, so
    large runs, or any run on a busy node, belong on batch. Only a warning; other machines are not checked."""
    if not os.uname().nodename.startswith("lxplus"):
        return None
    load, cores = os.getloadavg()[1], os.cpu_count()
    reasons = ["%d events are many for lxplus (more than %d)" % (events, limit)] if events > limit else []
    if load > LXPLUS_LOAD * cores:
        reasons.append("this node is busy (load %.0f on %d cores)" % (load, cores))
    return "%s: better on batch (-where batch)" % " and ".join(reasons) if reasons else None


def check_proxy(path):
    p = subprocess.run(["voms-proxy-info", "-file", path, "-timeleft"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    last = p.stdout.strip().split("\n")[-1]
    if p.returncode != 0 or not last.isdigit() or int(last) < 3600:
        sys.exit("\nNo valid grid proxy at %s. Run:\n  voms-proxy-init -voms cms -rfc -valid 192:00 --out %s" % (path, path))
    return int(last) / 3600.0


def parse(year, doc):
    user = getpass.getuser()
    eos = "/eos/user/%s/%s" % (user[0], user)
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    if year is None:
        ap.add_argument("-year", choices=list(YEARS) + run3.NOT_PREPARED, metavar="YEAR", help="data-taking period, needed for all but -status: " + ", ".join(YEARS))
    ap.add_argument("-events", type=int, metavar="N", help="number of events of each sample (default: all)")
    ap.add_argument("-where", choices=["local", "batch", "grid"], default="local",
                    help="local = here on lxplus (default), batch = HTCondor, grid = CRAB")
    ap.add_argument("-submit", action="store_true", help="batch and grid: really submit the jobs")
    ap.add_argument("-status", action="store_true", help="show the state of the batch and CRAB runs that are not finished; it also repeats "
                    "CRAB jobs that failed for good, at other sites or on batch, and prints a line for each such action")
    ap.add_argument("-resubmit", action="store_true", help="with -status and -sample: repeat the failed CRAB jobs of these samples on CRAB, "
                    "not on batch; if only the last few jobs hang, stop the CRAB task (crab kill) and send them to batch at the next -status")
    ap.add_argument("-join", action="store_true", help="with -submit: join the small Nano files of the complete samples on batch; -status then "
                    "checks the joined files, puts them in the place of the small ones, and deletes those")
    ap.add_argument("-size", type=float, metavar="GB", default=0.2,
                    help="-join: smallest size of a joined file (default: %(default)s, which gives 0.2 to 0.4, or one file for a smaller sample)")
    ap.add_argument("-close", action="store_true", help="with -status and -sample: end these MC samples without their last CRAB jobs, which are "
                    "stopped (cannot be undone); with -join and -sample: join these MC samples from batch without the files that cannot be made. "
                    "At most 2%% of the events; they are listed with their real number of events in A1_closed_<year>.txt. Not for data")
    ap.add_argument("-watch", type=float, default=0, metavar="S",
                    help="-status: stay open and refresh every S seconds, for example 60; Ctrl-C closes it (default: print once)")
    ap.add_argument("-sample", nargs="+", metavar="NAME",
                    help="only these samples, for example  -sample TTWJetsToQQ,ZZ  (short names, as in the names of "
                         "the Nano files, or full names)")
    ap.add_argument("-samples", metavar="FILE",
                    help="file with the samples to produce, lines with # are skipped (default: A1_samples_%s.txt)" % (year or "<year>"))
    ap.add_argument("-skim", choices=["none", "lepton", "stepB"],
                    help="stepB = batch: keep only events that can be used in step B (cuts in skim_core.py), and only its variables; "
                         "lepton = only the loose lepton cut before GloParT (A_skim.py); none = all events. The sums of weights "
                         "are always those of all events. Default: stepB on batch and grid, none for local")
    ap.add_argument("-data", action="store_true", help="the data in A1_samples_<year>_data.txt instead of the MC samples")
    ap.add_argument("-store", choices=["cms", "cern", "ihep"], default="cms",
                    help="where the Nano files go: cms = /eos/cms/store/user/<you> (default), cern = /eos/user, ihep = IHEP (batch only)")
    ap.add_argument("-block", type=float, metavar="GB",
                    help="batch: make at most this much Nano in one run, 0 = no limit (default 200, for -store ihep 1000)")
    ap.add_argument("-redo", action="store_true", help="batch: also make the Nano files that exist already")
    ap.add_argument("-file", metavar="TEXT", help="use only MiniAOD files whose name contains TEXT")
    ap.add_argument("-variables", choices=["slim", "all"], default="slim",
                    help="slim = without what steps B and C do not use, see A_variables.py (default)")
    ap.add_argument("-part_scores", choices=["selected", "all"], default="all",
                    help="store all 316 GloParT v2 scores (default) or the 37 that Youpeng stores")
    ap.add_argument("-events_per_job", type=int, metavar="N",
                    help="batch and grid: events per job, 0 = one job per file (default: chosen for the shortest run)")
    ap.add_argument("-tag", default="", help="for tests: write to <outbase>/test/<tag>/ (default: none)")
    ap.add_argument("-threads", type=int, default=1)
    ap.add_argument("-hours", type=int, help="batch: maximum run time per job (default: from its events)")
    ap.add_argument("-force", action="store_true", help="run also with more than %d events here, or with too little space on EOS" % LOCAL_LIMIT)
    ap.add_argument("-outbase", help="another folder for the Nano files (default: tt1lWcb/Nano in the area of -store)")
    ap.add_argument("-workdir", default=os.path.join(here, "A1_jobs"), help="configurations and logs")
    ap.add_argument("-cmssw", help="built release (default: the one of the period in cmssw_areas)")
    ap.add_argument("-proxy", default=os.path.expanduser("~/private/x509up_cms"))
    ap.add_argument("-lumi_mask", metavar="JSON", help="grid: only the lumi sections in this JSON, file or URL (default: all; step B applies the golden JSON to data)")
    args = ap.parse_args()
    args.year = year = year or args.year
    args.proxy, args.workdir = os.path.abspath(args.proxy), os.path.abspath(args.workdir)
    args.cmssw = args.cmssw or "%s/cmssw_areas/%s" % (eos, software(None if args.status else year).area)
    if (args.resubmit or args.close) and not ((args.status or args.join and args.close) and args.sample and year):   # the same sample may be open for several periods
        ap.error("-resubmit and -close need -status (or, to close a batch sample, -join), -year and -sample, for example  "
                 "-year 2017 -status -resubmit -sample TTToHadronic")
    if args.resubmit and args.close:
        ap.error("-resubmit or -close, not both")
    if args.status:   # it shows the batch runs of all periods
        return args
    if not year:
        ap.error("choose the period, for example  -year 2018")
    if is_run3(year):
        stop = run3.not_ready(year, args)
        if stop:
            sys.exit("\nSTOPPED: %s. Nothing was started." % stop)
    args.samples = args.samples or os.path.join(here, "A1_samples_%s%s.txt" % (year, "_data" if args.data else ""))
    if args.events is not None and args.events <= 0:
        ap.error("-events must be positive; leave it out for all events")
    if args.events_per_job is not None and args.events_per_job < 0:
        ap.error("-events_per_job cannot be negative")
    if args.skim is None:
        args.skim = "none" if args.where == "local" else "stepB"
    if args.skim == "stepB" and args.where == "local":
        ap.error("-skim stepB works only with -where batch or grid")
    if args.skim == "stepB" and not os.path.exists(os.path.join(here, "B1_branches_%s.txt" % year)):
        sys.exit("\nSTOPPED: the skim is not ready for %s (no B1_branches_%s.txt), and all its Nano would not fit on EOS.\n"
                 "To keep all events on purpose: add  -skim none" % (year, year))
    if args.store == "ihep" and args.where != "batch":
        ap.error("-store ihep works only with -where batch")
    if args.block is None:
        args.block = 1000 if args.store == "ihep" else 200
    args.outbase = args.outbase or area("cern" if args.store == "cern" else "cms", year)
    args.tmp = os.path.join(args.outbase, year, "tmp")   # software package, pieces, copies of MiniAOD files
    return args


def main(year=None, doc=None):
    """year: a key of YEARS, or None to take it from the option -year"""
    args = parse(year, doc)
    year = args.year
    os.environ["X509_USER_PROXY"] = args.proxy
    if args.status:
        import A_grid
        import A_join
        grid = A_grid.View(args)
        lines = A_join.status(args)
        if lines:
            table([("Joining files", lines)])
        some = bool(glob.glob(os.path.join(args.workdir, "*_batch_*")))
        if lines and not grid.runs and not some:
            return
        batch = open_batch_runs(args) if some or not grid.runs else []
        show_status(batch, args.watch, grid.look)
        return
    close_runs(args)
    steps = Steps()

    if is_run3(year):
        run3.check(args)
    for part in () if is_run3(year) else ("src", "python"):   # EOS has shown an empty python folder on one lxplus node for a while
        if not glob.glob(os.path.join(args.cmssw, part, "PhysicsTools/NanoTuples/*")):
            sys.exit("\nNanoTuples is not built in %s, or EOS does not show it on this node now:\n"
                     "%s/PhysicsTools/NanoTuples is empty. Try another lxplus node." % (args.cmssw, part))
    hours = check_proxy(args.proxy)

    import A_join
    if args.sample:
        names = full_names(args.sample, args.samples)
    else:   # -join: all samples that have files, also those after a #, which are often the finished ones
        names = A_join.samples_made(args, year) if args.join else read_samples(args.samples)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        samples = list(pool.map(lambda n: look_up(n, year, args), names))
    is_data = samples[0]["is_data"]
    if any(x["is_data"] != is_data for x in samples):
        sys.exit("\nData and MC need different configurations: run them separately")
    if len({(x["outdir"], x["name"]) for x in samples}) < len(samples):
        sys.exit("\nTwo of the samples would get the same output names")
    if args.join:
        return A_join.run(samples, year, args)
    if args.where != "local":
        joined = A_join.joined(args, year)
        if any(x["name"] in joined for x in samples):
            print("LEFT OUT, complete and joined already: %s" % ", ".join(x["name"] for x in samples if x["name"] in joined))
            samples = [x for x in samples if x["name"] not in joined]
            if not samples:
                sys.exit("Nothing to do")
        double = other_route(samples, args)
        if double:
            print("LEFT OUT, made %s already: %s" % ("on the grid" if args.where == "batch" else "on batch", ", ".join(double)))
            samples = [x for x in samples if x["name"] not in double]
            if not samples:
                sys.exit("Nothing to do")
    if args.where == "grid":   # CRAB splits and tracks the jobs itself
        import A_grid
        return A_grid.run(samples, is_data, year, args, steps)

    run_name = None
    while not run_name or os.path.exists(os.path.join(args.workdir, run_name)):   # not in the same second as another run
        run_name = "%s_%s_%s" % (year, args.where, time.strftime("%Y%m%d_%H%M%S"))
    pieces = os.path.join(args.tmp, "pieces", run_name)
    planned = [make_tasks(x, args, pieces, 0, ()) for x in samples]   # one task per Nano file
    outputs = [t["final"] for p in planned for t in p]
    # a file that exists or is being made at CERN is not made again at IHEP, and the other way round for the queue
    at_cern = {x: x.replace(IHEP % getpass.getuser(), args.outbase) for x in outputs}
    exist, busy = set(sizes(outputs)), set()
    if args.store == "ihep":
        exist |= {x for x in outputs if os.path.exists(at_cern[x])}
    if args.where == "batch" and args.outbase == area("cms", year):   # the 2017 signal and ttW were made in the other area
        exist |= {x for x in outputs if os.path.exists(at_cern[x].replace(args.outbase, area("cern", year)))}
    together, free, step, coming = 1, None, 0, 0
    if args.where == "batch":
        queued = in_queue(args)
        coming = sum(gb for x, gb in queued.items() if x.startswith(os.path.dirname(args.outbase)))
        queued = {x.replace(IHEP % getpass.getuser(), args.outbase) for x in queued}
        busy = {x for x in outputs if at_cern[x] in queued}
        processed = set() if args.redo else no_longer_needed(outputs, args, year)
        exist -= processed
        skip = busy if args.redo else busy | exist | processed
        missing = [t for p in planned for t in p if t["final"] not in skip]
        block = one_block(missing, args)
        if args.redo and len(block) < len(missing):
            sys.exit("\nSTOPPED: -redo starts from the first file every time, so it never gets past one block of %.0f GB.\n"
                     "  Move the old Nano files away and run without -redo, or add  -block 0" % args.block)
        skip = skip | {t["final"] for t in missing[len(block):]}
        for t in block:
            t["cost"] = cost([t], args)
        chosen, readers = choose_sites(block, samples, readers_now(args))
        together, free = jobs_at_once(args.threads, readers)
        step = args.events_per_job
        if step is None:
            step = split_size(cost(block, args), together)
            planned = [make_tasks(x, args, pieces, step / event_cost(x["name"], args), skip, chosen) for x in samples]
        else:
            planned = [make_tasks(x, args, pieces, step, skip, chosen) for x in samples]
    tasks = [t for p in planned for t in p]
    if args.where == "batch":
        tasks = mix_sites(tasks)
    if not tasks:
        sys.exit("\nNothing to do: of the %d Nano files, %d exist, %d are being made by earlier jobs%s.\n"
                 "To make the existing ones again: add  -redo" % (
                     len(outputs), len(exist), len(busy), " and %d have their trees or skim" % len(processed) if processed else ""))
    if args.where == "batch" and len(tasks) > MAX_SUBMIT:
        sys.exit("\nSTOPPED: %d jobs, but one run can have %d. Comment out some samples in %s and run them\n"
                 "after these, or use more events per job." % (len(tasks), MAX_SUBMIT, near(args.samples)))
    outputs, already = list(finals(tasks)), len(exist)
    exist &= set(outputs)
    longest = max(t["events"] for t in tasks)
    slowest = max(cost([t], args) for t in tasks)
    args.hours = args.hours or int(4 * slowest / SPEED_SLOW / 3600) + 2
    total = sum(t["events"] for t in tasks)
    scores = run3.SCORES if is_run3(year) else "GloParT v2: %s" % ("all 316 scores" if args.part_scores == "all" else "37 of 316 scores")

    def output_gb(p):
        return nano_gb(p, args)

    if args.where == "local":
        eta = OVERHEAD + total / SPEED
        eta = "%s, ready at %s" % (words(eta), time.strftime("%a %d %b %H:%M", time.localtime(time.time() + eta)))
    else:
        minutes = batch_minutes(cost(tasks, args), len(tasks), slowest, together, len({t["site"] for t in tasks}))
        eta = "%s from submission to the last job, if %d run at once" % (
            "%.0f min" % minutes if minutes < 120 else "%.0f h" % (minutes / 60), min(len(tasks), together))
    whole = sum(f["events"] for x in samples for f in x["every"])
    percent = 100.0 * total / whole
    share = "%d of %s events (%s%%)" % (
        total, events_text(whole), "%.0f" % percent if percent >= 10 else "%.2g" % percent)
    others = []
    for x, p in zip(samples, planned):
        others += other_outputs(p, x["outdir"], x["name"], x["ids"])

    print(("[  step 1:  MiniAOD -> Nano   %s   %s  ]" % (year, args.where)).center(WIDTH, "-"))
    first = samples[0]
    outdir = first["outdir"]
    if len(samples) == 1:
        every = first["every"]
        inputs = sorted({t["lfn"] for t in tasks})
        full = [name for name, n, ok in first["sites"] if ok]
        part = ["%s (%d)" % (name, n) for name, n, ok in first["sites"] if not ok]
        if len(part) > 4:
            part = part[:4] + ["%d more sites" % (len(part) - 4)]
        index = {f["name"]: i for i, f in enumerate(every, 1)}
        used = [every[index[name] - 1] for name in inputs]
        used_gb = sum(f["size"] for f in used) / 1e9
        where = "at " + ", ".join(full) if full else "no site has all files; partly at " + ", ".join(part)
        rows = [
            ("Sample", first["primary"]),
            ("Setup", "%s, %s, %s" % (software(year).release, first["campaign"], first["conditions"])),
            ("Events", share),
            ("Input", "%s, %.*f GB, %s" % (
                os.path.basename(inputs[0]) if len(inputs) == 1 else "%d of %d MiniAOD files" % (len(inputs), len(every)),
                0 if used_gb >= 100 else 1, used_gb, where))]
    else:
        lines = ["%-44s %8s %7s %7s %6s %7s" % ("", "events", "files", "to make", "jobs", "GB")]
        for x, p in zip(samples, planned):
            lines.append("%-44s %8s %7d %7d %6d %7.1f%s" % (
                x["name"][:44], events_text(sum(f["events"] for f in x["every"])), len(x["every"]), len(finals(p)), len(p),
                output_gb(p), "" if any(ok for _, _, ok in x["sites"]) else "  not all on disk"))
        lines.append("%-44s %8s %7d %7d %6d %7.1f" % (
            "all %d samples" % len(samples), events_text(whole), sum(len(x["every"]) for x in samples), len(outputs), len(tasks),
            output_gb(tasks)))
        rows = [("Setup", software(year).release), ("Samples", lines), ("Events", share)]
    rows += [("Variables", "%s, %s" % ("counted at the end" if is_data else "about %d" % ((run3.NANO if is_run3(year) else NANO)[args.variables, args.part_scores][2] + (OTHER_PATHS.get(year, 0) if args.variables == "slim" else 0)), scores))]
    if args.where == "batch" or args.skim != "none":
        rows.append(("Skim", {"none": "none, all events are kept", "lepton": "only events with a loose lepton",
                              "stepB": "loose lepton before GloParT, then the cuts of step B (skim_core.py)"}[args.skim]))
    gb = output_gb(tasks)
    size = "%.0f MB" % (1e3 * gb) if gb < 1 else "%.1f GB" % gb
    space = free_space(args.outbase)
    if space is not None:
        size += "; %.0f GB free on EOS%s" % (space, ", used only for the pieces" if args.store == "ihep" else "")
    name = os.path.basename(outputs[0]) if len(outputs) == 1 else (
        first["name"] if len(samples) == 1 else "<sample>") + "_<id>.root"
    rows.append(("Output", ["%s/%s" % (outdir, name),
                            "%s, about %s" % ("1 file" if len(outputs) == 1 else "%d files, one per MiniAOD file" % len(outputs), size)]))
    if args.where == "batch":
        rows.append(("Jobs", "%d job%s, %s%d events each%s" % (
            len(tasks), "" if len(tasks) == 1 else "s", "" if longest == min(t["events"] for t in tasks) else "up to ", longest,
            "; %d free cores now" % free if free else "")))
        used = collections.Counter(t["site"] for t in tasks)
        rows.append(("Read from", ", ".join("%s %d%%" % (x, round(100.0 * n / len(tasks))) for x, n in used.most_common(5)) +
                     (" and %d more sites" % (len(used) - 5) if len(used) > 5 else "")))
        slow = sorted({t["sample"] for t in tasks if t["site"] not in DIRECT_SITES})
        if slow:
            rows.append(("Warning", ["no site that batch jobs can read well has all files of these; better on CRAB (-where grid):"] + slow))
        if already or busy or processed:
            rows.append(("Skipped", "Nano files: " + ", ".join("%d %s" % (n, x) for n, x in (
                (already, "exist"), (len(busy), "are being made by earlier jobs"), (len(processed), "have their trees or skim")) if n)))
        if len(block) < len(missing):
            rows.append(("Block", "%d of %d missing files now%s; the same command makes the next ones" % (
                len(block), len(missing), ", at most %.0f GB" % args.block if args.block else "")))
    busy_node = lxplus_warning(total) if args.where == "local" else None
    if busy_node:
        rows.append(("Warning", busy_node))
    if hours < 24 or args.where == "batch" and hours < minutes / 20:   # three times the expected length
        rows.append(("Warning", "the grid proxy ends in %.0f h: renew it first, jobs that start later would fail" % hours))
    if exist:
        rows.append(("Warning", "%d of %d output files exist and will be replaced" % (len(exist), len(outputs))))
    if others:
        rows.append(("Warning", ["%d file%s from another split of the same MiniAOD in this folder: do not use both," % (
            len(others), "" if len(others) == 1 else "s"),
            "the same events may count twice (%s%s)" % (others[0], "" if len(others) == 1 else ", ...")]))
    table(rows)
    print(banner("ETA  ~ " + eta), flush=True)
    if args.where == "local" and total > LOCAL_LIMIT and not args.force:
        sys.exit("\nSTOPPED: %d events would take about %s here on lxplus, which is shared.\n"
                 "  Test:       add  -events 1000\n  Everything: add  -where batch\n"
                 "  Really run it here:  add  -force" % (total, words(total / SPEED)))

    here = min(gb, PIECES_GB) if args.store == "ihep" else gb   # GB that this run needs on EOS at CERN
    if space is not None and here + coming > 0.9 * space and not args.force:
        sys.exit("\nSTOPPED: the output needs about %.0f GB%s and %.0f GB are free on EOS.\n"
                 "  Make the trees of finished Nano files and delete those, use a smaller  -block,  or add  -force" % (
                     here, ", the jobs in the queue %.0f GB more" % coming if coming >= 1 else "", space))

    workdir = os.path.join(args.workdir, run_name)
    os.makedirs(workdir)

    steps.begin("Write the cmsRun configuration")
    cfg = make_config(year, is_data, args, workdir)
    with open(os.path.join(workdir, "tasks.json"), "w") as f:
        json.dump({"dataset": ", ".join(x["dataset"] for x in samples), "started": steps.start,
                   "together": together, "options": vars(args), "tasks": tasks}, f, indent=1)
    steps.done("%s" % near(workdir))

    if not args.tag and args.store != "ihep":
        link_output(outdir, "Nano_%s_%s" % (year, "Data" if is_data else "MC"))
    worker = os.path.join(workdir, "worker.sh")
    scripts = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(scripts, "A_variables.py")) as f, open(os.path.join(scripts, "A_skim.py")) as g:
        variables, skim = f.read(), g.read()
    soft, trim, code = software(year), "%s %s" % (year[:4], "data" if is_data else "mc") if args.variables == "slim" else "", WORKER
    if is_run3(year):
        with open(os.path.join(scripts, "A_run3.py")) as f:
            variables = f.read()
        layer = run3.LAYER if args.where == "local" else '$(dirname "$CFG")/%s' % os.path.basename(run3.LAYER)
        trim, code = "%s %s %s %s" % (year, "data" if is_data else "mc", args.variables, layer), WORKER.replace("python ", "python3 ")
        code = code.replace("cd @RELEASE@/src", "cd %s/src" % os.path.basename(args.cmssw))   # the folder in the package
    final_skim = ""
    if args.skim == "stepB":   # written by the worker next to pieces.py, which then uses it
        for target, name in (("skim_core.py", run3.SKIM if is_run3(year) else "skim_core.py"), ("needed.txt", "B1_branches_%s.txt" % year)):
            if not os.path.exists(os.path.join(scripts, name)):
                sys.exit("\n-skim stepB needs %s next to the scripts" % name)
            with open(os.path.join(scripts, name)) as f:
                final_skim += "cat > %s <<'END_OF_FILE'\n%s\nEND_OF_FILE\n" % (target, f.read().rstrip())
    with open(worker, "w") as f:
        f.write(code.replace("@CONTAINER@", soft.container).replace("@ARCH@", soft.arch)
                .replace("@RELEASE@", soft.release).replace("@CMSSW@", args.cmssw).replace("@PIECES@", PIECES.strip())
                .replace("@TRIM@", trim)
                .replace("@VARIABLES@", variables.strip()).replace("@SKIM@", skim.strip()).replace("@FINAL_SKIM@\n", final_skim).replace("@YEAR@", year))
    os.chmod(worker, 0o755)
    if args.where == "batch":
        steps.begin("Prepare %d batch job%s" % (len(tasks), "" if len(tasks) == 1 else "s"))
        rows = submit_batch(tasks, cfg, worker, args, workdir, steps, together)
        table(rows)
        return

    steps.begin("Process %d events" % total)
    env = dict(os.environ, A1_REPORT=str(max(1, min(100, total // 100))))
    results = []
    for i, t in enumerate(tasks):
        label = "Process" + (" file %d/%d" % (i + 1, len(tasks)) if len(tasks) > 1 else "")
        results.append(run_with_bar([worker, cfg, t["input"], str(t["first"]), str(t["maxevents"]), t["output"],
                                     str(args.threads)], t["events"], os.path.join(workdir, "task_%d.log" % i), env, label))

    steps.begin("Check the output")
    good = [res.get("events") == t["events"] and os.path.isfile(t["output"]) for t, res in zip(tasks, results)]
    steps.done()
    made = sum(os.path.getsize(t["output"]) for t, ok in zip(tasks, good) if ok)
    done = sum(res.get("events", 0) for res in results)
    kept = sum(res.get("kept", 0) for res in results)
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [("Status", "OK, all %d events are in the output" % total if all(good) else
             "INCOMPLETE: %d of %d files are good" % (sum(good), len(good))),
            ("Events", share + ("" if args.skim == "none" else "; %d kept, %.1f%%" % (kept, 100.0 * kept / max(1, done)))),
            ("Variables", "%s, %s" % (results[0].get("branches", "?"), scores)),
            ("Output", [("" if ok else "BAD  ") + t["output"] for t, ok in zip(tasks, good)]),
            ("Output size", "%.1f MB, %.2f kB per event" % (made / 1e6, made / 1e3 / max(1, kept))),
            ("Speed", "%.1f events/s, start-up included" % (done / max(1, sum(res["seconds"] for res in results)))),
            ("Logs", near(workdir) + "/")]
    if all(good) and not is_run3(year):   # the references of Youpeng are for Run 2
        rows.append(("Next", "python3 %s %s" % (near(os.path.join(here, "A2_Compare_Nano.py")), tasks[0]["output"])))
    table(rows)
    rule("end", words(time.time() - steps.start))
    if not all(good):
        sys.exit(1)
