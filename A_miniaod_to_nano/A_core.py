"""Shared code of the A1 scripts: MiniAODv2 -> custom NanoAODv9 (NanoTuples).

The year scripts (A1_NanoTuples_Run2_2017.py, ...) only choose the year and call main().
One "task" is one MiniAOD file, or a block of events of it. The same worker script runs a
task on lxplus (--where local) or on HTCondor (--where batch). --where grid writes a CRAB
configuration that uses the same cmsRun configuration.
"""
import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import time

RELEASE = "CMSSW_10_6_31"
ARCH = "slc7_amd64_gcc700"
CONTAINER = "/cvmfs/cms.cern.ch/common/cmssw-el7"
REDIRECTOR = "root://cms-xrd-global.cern.ch/"

# Conditions and eras: identical to Youpeng's scripts/run-{mc,data}-<year>.sh
# (branch dev-part-UL-ttH of hss-nano).
YEARS = {
    "2016pre":  dict(campaign="RunIISummer20UL16MiniAODAPVv2", era="Run2_2016_HIPM",
                     mc="106X_mcRun2_asymptotic_preVFP_v11", data="106X_dataRun2_v35"),
    "2016post": dict(campaign="RunIISummer20UL16MiniAODv2", era="Run2_2016",
                     mc="106X_mcRun2_asymptotic_v17", data="106X_dataRun2_v35"),
    "2017":     dict(campaign="RunIISummer20UL17MiniAODv2", era="Run2_2017",
                     mc="106X_mc2017_realistic_v9", data="106X_dataRun2_v35"),
    "2018":     dict(campaign="RunIISummer20UL18MiniAODv2", era="Run2_2018",
                     mc="106X_upgrade2018_realistic_v16_L1v1", data="106X_dataRun2_v35"),
}

# Added to the top of the cmsRun configuration by --part-scores all: store every
# GloParT v2 output instead of the selected 37. The NanoTuples code is not modified.
ALL_SCORES = """
import PhysicsTools.NanoTuples.hwwTagger.pfMassDecorrelatedInclParticleTransformerV2_cff as _gpt
_gpt._pfMassDecorrelatedInclParticleTransformerV2JetTagsAllSelected = _gpt._pfMassDecorrelatedInclParticleTransformerV2JetTagsAll
"""

WORKER = r"""#!/bin/bash
# usage: worker.sh <config.py> <input> <first event> <events, -1 = all> <output> <threads>
set -e
CFG=$1; INPUT=$2; SKIP=$3; NEV=$4; OUTPUT=$5; NTHR=$6
if [ "$IN_EL7" != "1" ]; then
    export IN_EL7=1
    exec @CONTAINER@ --command-to-run /bin/bash "$0" "$@"
fi
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=@ARCH@
WORK=$(mktemp -d "${TMPDIR:-/tmp}/A1_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
CFG=$(readlink -f "$CFG")
if [ -n "$SANDBOX" ]; then
    cd "$WORK" && xrdcp -s "$SANDBOX" sandbox.tgz && tar xzf sandbox.tgz && rm sandbox.tgz
    cd @RELEASE@/src && scramv1 b ProjectRename > /dev/null
else
    cd "@CMSSW@/src"
fi
eval "$(scramv1 runtime -sh)"
cd "$WORK"
echo "host $(hostname)  release $CMSSW_BASE  input $INPUT  first $SKIP  events $NEV"
START=$(date +%s)
A1_INPUT="$INPUT" A1_SKIP="$SKIP" A1_NEV="$NEV" A1_THREADS="$NTHR" cmsRun -j fjr.xml "$CFG"
echo "cmsRun wall time: $(( $(date +%s) - START )) s"
python - <<'PY'
import ROOT
f = ROOT.TFile.Open("nano.root")
assert f and not f.IsZombie() and not f.TestBit(ROOT.TFile.kRecovered), "bad output file"
t = f.Get("Events")
print("output: %d events, %d branches, %.2f kB/event" % (
    t.GetEntries(), t.GetListOfBranches().GetEntries(), f.GetSize() / 1e3 / max(1, t.GetEntries())))
PY
case "$OUTPUT" in
    root://*) xrdcp -s -f -p --cksum adler32 nano.root "$OUTPUT" ;;
    *) mkdir -p "$(dirname "$OUTPUT")" && cp nano.root "$OUTPUT.part" && mv "$OUTPUT.part" "$OUTPUT" ;;
esac
echo "written: $OUTPUT"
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
"""


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def das(query):
    exe = shutil.which("dasgoclient") or "/cvmfs/cms.cern.ch/common/dasgoclient"
    p = subprocess.run([exe, "-query", query, "-json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=600)
    if p.returncode != 0:
        sys.exit("DAS failed for '%s': %s" % (query, p.stderr.strip()[:300]))
    return json.loads(p.stdout or "[]")


def pick_dataset(text, year):
    """Return the one dataset meant by text: a full DAS name or a primary dataset name."""
    if text.startswith("/"):
        return text
    found = sorted({d["name"] for r in das("dataset=/%s/%s-106X*/MINIAODSIM" % (text, YEARS[year]["campaign"]))
                    for d in r.get("dataset", []) if d.get("name")})
    if len(found) != 1:
        sys.exit("%d datasets match '%s'; give the full name:\n  %s" % (len(found), text, "\n  ".join(found)))
    return found[0]


def list_files(dataset):
    files = {}
    for rec in das("file dataset=%s" % dataset):
        for f in rec.get("file", []):
            if f.get("nevents") and f.get("is_file_valid", 1):
                files[f["name"]] = {"name": f["name"], "events": f["nevents"], "size": f.get("size", 0)}
    if not files:
        sys.exit("DAS returned no files for %s" % dataset)
    return [files[k] for k in sorted(files)]


def make_config(year, is_data, args, workdir):
    """Write the cmsRun configuration once, with cmsDriver.py inside the el7 container."""
    y = YEARS[year]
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
cmsDriver.py --%s -n -1 --no_exec --python_filename "%s" --eventcontent %s --datatier %s \\
  --conditions %s --step NANO --era %s,run2_nanoAOD_106Xv2 \\
  --customise PhysicsTools/NanoTuples/nanoTuples_cff.nanoTuples_customize%s \\
  --customise_commands 'process.source.duplicateCheckMode = cms.untracked.string("noDuplicateCheck")' \\
  --filein file:input.root --fileout file:nano.root
""" % (ARCH, args.cmssw, workdir, kind, cfg, tier, tier, y[kind], y["era"], "Data" if is_data else "MC"))
    run([CONTAINER, "--command-to-run", "/bin/bash", script])
    with open(cfg) as f:
        text = f.read()
    head = "import FWCore.ParameterSet.Config as cms\n"
    if text.count(head) != 1:
        sys.exit("unexpected cmsDriver output, cannot patch %s" % cfg)
    if args.part_scores == "all":
        text = text.replace(head, head + ALL_SCORES)
    with open(cfg, "w") as f:
        f.write(text + OVERRIDES)
    return cfg


def make_tasks(files, args, outdir):
    """Split files into (input, first event, events, output). events = -1 means the whole file."""
    tasks, left = [], args.nevents if args.nevents > 0 else None
    for f in files:
        total = f["events"] if left is None else min(f["events"], left)
        step = args.events_per_job if args.events_per_job > 0 else total
        base = os.path.basename(f["name"])[:-len(".root")]
        for first in range(0, total, step):
            n = min(step, total - first)
            whole = n == f["events"]
            name = base + ("" if whole else "_%d_%d" % (first, first + n)) + ".root"
            src = f["name"] if ":" in f["name"] else REDIRECTOR + f["name"]
            tasks.append({"input": src, "first": first, "events": n, "maxevents": -1 if whole else n,
                          "output": os.path.join(outdir, name)})
        if left is not None:
            left -= total
            if left <= 0:
                break
    return tasks


def on_eos(path):
    return "root://eosuser.cern.ch/" + path if path.startswith("/eos/user/") else path


def submit_batch(tasks, cfg, worker, args, workdir):
    if not workdir.startswith("/afs/"):
        sys.exit("HTCondor at CERN needs its submit directory on AFS: use --workdir /afs/...")
    sandbox = os.path.join(args.outbase, "sandbox", "%s_%s.tgz" % (RELEASE, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(os.path.dirname(sandbox), exist_ok=True)
    run(["tar", "czf", sandbox, "--exclude=.git", "--exclude=tmp", "--exclude=*.root", "--exclude=*.log",
         "-C", os.path.dirname(args.cmssw), os.path.basename(args.cmssw)])
    os.makedirs(os.path.join(workdir, "log"), exist_ok=True)
    with open(os.path.join(workdir, "tasks.txt"), "w") as f:
        for t in tasks:
            f.write("%s %d %d %s\n" % (t["input"], t["first"], t["maxevents"], on_eos(t["output"])))
    for d in {os.path.dirname(t["output"]) for t in tasks}:
        os.makedirs(d, exist_ok=True)
    jdl = os.path.join(workdir, "A1.sub")
    with open(jdl, "w") as f:
        f.write("""universe = vanilla
executable = %s
arguments = %s $(input) $(first) $(nev) $(out) %d
environment = "SANDBOX=%s"
transfer_input_files = %s
transfer_output_files = ""
should_transfer_files = YES
use_x509userproxy = true
x509userproxy = %s
MY.SendCredential = True
request_cpus = %d
request_memory = %d
+MaxRuntime = %d
max_retries = 2
output = log/$(ClusterId).$(ProcId).out
error = log/$(ClusterId).$(ProcId).err
log = log/$(ClusterId).log
queue input, first, nev, out from tasks.txt
""" % (worker, os.path.basename(cfg), args.threads, on_eos(sandbox), cfg, args.proxy,
            args.threads, max(4000, 2000 * args.threads), args.hours * 3600))
    if args.submit:
        run(["condor_submit", "A1.sub"], cwd=workdir)
    else:
        print("\nNothing submitted. Look at %s, then add --submit." % jdl)


def write_crab(dataset, is_data, cfg, args, workdir, year):
    path = os.path.join(workdir, "crab_%s.py" % year)
    name = dataset.split("/")[1][:60] + "_" + os.path.basename(workdir)
    with open(path, "w") as f:
        f.write("""from CRABClient.UserUtilities import config
config = config()
config.General.requestName = '%s'
config.General.workArea = 'crab_projects'
config.JobType.pluginName = 'Analysis'
config.JobType.psetName = '%s'
config.JobType.sendExternalFolder = True   # the patched onnxruntime libraries
config.JobType.maxMemoryMB = 4000
config.Data.inputDataset = '%s'
config.Data.splitting = 'EventAwareLumiBased'
config.Data.unitsPerJob = %d
config.Data.publication = False
config.Data.outLFNDirBase = '/store/user/%s/tt1lWcb_Nano/%s/%s'
config.Site.storageSite = '%s'
""" % (name[:100], cfg, dataset, args.events_per_job or 20000, getpass.getuser(), args.tag, year, args.crab_site))
    print("\nCRAB configuration written, nothing submitted: %s" % path)
    if is_data:
        print("Add config.Data.lumiMask (golden JSON) before submitting data.")


def check_proxy(path):
    p = subprocess.run(["voms-proxy-info", "-file", path, "-timeleft"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    last = p.stdout.strip().split("\n")[-1]
    if p.returncode != 0 or not last.isdigit() or int(last) < 3600:
        sys.exit("No valid grid proxy at %s. Run:\n  voms-proxy-init -voms cms -rfc -valid 192:00 --out %s" % (path, path))
    print("proxy: %.1f h left" % (int(last) / 3600.0))


def main(year):
    user = getpass.getuser()
    eos = "/eos/user/%s/%s" % (user[0], user)
    ap = argparse.ArgumentParser(description="MiniAODv2 -> custom NanoAODv9, Run 2 %s" % year)
    ap.add_argument("--where", choices=["local", "batch", "grid"], default="local")
    ap.add_argument("--sample", default="TTToSemiLeptonic_Vcb_TuneCP5_13TeV-powheg-pythia8",
                    help="primary dataset name or full DAS name (default: the signal)")
    ap.add_argument("-n", "--nevents", type=int, default=1000, help="total events, -1 = all (default 1000)")
    ap.add_argument("--file-match", help="use only MiniAOD files whose name contains this text")
    ap.add_argument("--events-per-job", type=int, default=0, help="split files in blocks (0 = one job per file)")
    ap.add_argument("--part-scores", choices=["selected", "all"], default="selected",
                    help="GloParT v2 outputs to store: the usual 37, or all 316")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hours", type=int, default=8, help="batch: maximum run time")
    ap.add_argument("--submit", action="store_true", help="batch: really submit")
    ap.add_argument("--tag", default="test", help="version folder of the output, e.g. V1 (default: test)")
    ap.add_argument("--cmssw", default="%s/cmssw_areas/%s" % (eos, RELEASE))
    ap.add_argument("--outbase", default=eos + "/tt1lWcb_Nano")
    ap.add_argument("--workdir", default="A1_jobs", help="folder for configurations and logs")
    ap.add_argument("--proxy", default=os.path.expanduser("~/private/x509up_cms"))
    ap.add_argument("--crab-site", default="T3_CH_CERNBOX")
    args = ap.parse_args()

    if args.where == "local" and (args.nevents < 0 or args.nevents > 5000):
        sys.exit("lxplus is shared: run at most 5000 events with --where local")
    if not os.path.isdir(os.path.join(args.cmssw, "src/PhysicsTools/NanoTuples")):
        sys.exit("NanoTuples is not built in %s" % args.cmssw)
    args.proxy = os.path.abspath(args.proxy)
    check_proxy(args.proxy)
    os.environ["X509_USER_PROXY"] = args.proxy

    dataset = pick_dataset(args.sample, year)
    is_data = dataset.endswith("/MINIAOD")
    files = [f for f in list_files(dataset) if not args.file_match or args.file_match in f["name"]]
    if not files:
        sys.exit("no file matches '%s'" % args.file_match)
    primary, processed = dataset.split("/")[1:3]
    outdir = os.path.join(args.outbase, args.tag, year, "Data" if is_data else "MC", primary, processed)
    if args.part_scores == "all":
        outdir += "_allParT"
    tasks = make_tasks(files, args, outdir)
    print("dataset: %s\nfiles: %d   jobs: %d   events: %d\noutput: %s" % (
        dataset, len(files), len(tasks), sum(t["events"] for t in tasks), outdir))

    workdir = os.path.join(os.path.abspath(args.workdir), "%s_%s_%s" % (year, args.where, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(workdir)
    cfg = make_config(year, is_data, args, workdir)
    with open(os.path.join(workdir, "tasks.json"), "w") as f:
        json.dump({"dataset": dataset, "options": vars(args), "tasks": tasks}, f, indent=1)

    if args.where == "grid":
        return write_crab(dataset, is_data, cfg, args, workdir, year)
    worker = os.path.join(workdir, "worker.sh")
    with open(worker, "w") as f:
        f.write(WORKER.replace("@CONTAINER@", CONTAINER).replace("@ARCH@", ARCH)
                .replace("@RELEASE@", RELEASE).replace("@CMSSW@", args.cmssw))
    os.chmod(worker, 0o755)
    if args.where == "batch":
        return submit_batch(tasks, cfg, worker, args, workdir)
    for t in tasks:
        run([worker, cfg, t["input"], str(t["first"]), str(t["maxevents"]), t["output"], str(args.threads)])
