"""Shared code of the A1 scripts: MiniAODv2 -> custom NanoAODv9 (NanoTuples).

The year scripts (A1_MiniAOD_to_Nano_2017.py, ...) only choose the year and call main().
One "task" is one MiniAOD file, or a block of events of it. The same worker script runs a
task on lxplus (-where local) or on HTCondor (-where batch). -where grid writes a CRAB
configuration that uses the same cmsRun configuration.
"""
import argparse
import collections
import getpass
import glob
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import termios
import threading
import time

RELEASE = "CMSSW_10_6_31"
ARCH = "slc7_amd64_gcc700"
CONTAINER = "/cvmfs/cms.cern.ch/common/cmssw-el7"
REDIRECTOR = "root://cms-xrd-global.cern.ch/"
LOCAL_LIMIT = 20000   # events; lxplus is shared
SPEED = 10.0          # events/s on one core; 8 to 16 measured on lxplus on 26 Dec 2026
SPEED_BATCH = 5.0     # events/s on the first batch node, 26 Dec 2026
MEMORY = 3000         # MB per core; CERN batch reserves one more core for each further 3 GB
OVERHEAD = 45         # s per run: configuration, conditions, ParT model, output check
KB_PER_EVENT = {"selected": 2.6, "all": 3.0}      # custom Nano, 2017 signal, plus KB_PER_FILE
KB_PER_FILE = 2800
BRANCHES_MC = {"selected": 1710, "all": 1989}     # custom Nano, 2017 signal
WIDTH = 100
TAILS = 10             # live logs read per refresh of -status
PART = 15000          # events per batch job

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

# Added to the top of the cmsRun configuration by -part_scores all: store every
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
A1_INPUT="$INPUT" A1_SKIP="$SKIP" A1_NEV="$NEV" A1_THREADS="$NTHR" python -c '
import resource, subprocess, sys
code = subprocess.call(sys.argv[1:])
print("peak memory: %.0f MB" % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0))
sys.exit(code if code >= 0 else 128 - code)
' cmsRun -j fjr.xml "$CFG"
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
    process.MessageLogger.cerr.FwkReport.reportEvery = int(_os.environ.get('A1_REPORT', '1000'))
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
                    m = re.match(r"output: (\d+) events, (\d+) branches, ([\d.]+) kB/event", line)
                    if m:
                        info = {"events": int(m.group(1)), "branches": int(m.group(2)), "kB": float(m.group(3))}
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
                text = "[%s] %s" % (("#" * int(n * frac)).ljust(n, "."), text)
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
    found = sorted({d["name"] for r in das("dataset=/%s/%s-106X*/MINIAODSIM" % (text, YEARS[year]["campaign"]))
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
    run_quiet([CONTAINER, "--command-to-run", "/bin/bash", script], os.path.join(workdir, "make_config.log"))
    with open(cfg) as f:
        text = f.read()
    head = "import FWCore.ParameterSet.Config as cms\n"
    if text.count(head) != 1:
        sys.exit("\nunexpected cmsDriver output, cannot patch %s" % cfg)
    if args.part_scores == "all":
        text = text.replace(head, head + ALL_SCORES)
    with open(cfg, "w") as f:
        f.write(text + OVERRIDES)
    return cfg


def make_tasks(files, args, outdir, sample, ids):
    """Split files into (input, first event, events, output). events = -1 means the whole file.
    Output, batch: <sample>_<file id>_<job>_of_<all jobs of this run>.root
            local: <sample>_<file id>.root for a whole file, else <sample>_<file id>_ev<first>-<last>.root
    and _37scores before .root with -part_scores selected."""
    tasks, left = [], args.events
    for f in files:
        total = f["events"] if left is None else min(f["events"], left)
        step = args.events_per_job if args.events_per_job > 0 else total
        for first in range(0, total, step):
            n = min(step, total - first)
            whole = n == f["events"]
            part = "" if whole else "_ev%d-%d" % (first + 1, first + n)
            src = f["name"] if ":" in f["name"] else REDIRECTOR + f["name"]
            tasks.append({"input": src, "first": first, "events": n, "maxevents": -1 if whole else n,
                          "output": (sample + "_" + ids[f["name"]], part)})
        if left is not None:
            left -= total
            if left <= 0:
                break
    for n, t in enumerate(tasks, 1):
        stem, part = t["output"]
        if args.where == "batch":
            part = "_%0*d_of_%d" % (len(str(len(tasks))), n, len(tasks))
        t["output"] = os.path.join(outdir, stem + part + ("" if args.part_scores == "all" else "_37scores") + ".root")
    return tasks


def other_outputs(tasks, outdir, sample, ids):
    """Nano files already in outdir from the same MiniAOD files but from another split of the events."""
    ours = {os.path.basename(t["output"]) for t in tasks}
    stems = {"%s_%s" % (sample, ids[t["input"].replace(REDIRECTOR, "", 1)]) for t in tasks}
    ending = re.compile(r"(_ev\d+-\d+|_\d+(_of_\d+)?)?(_37scores)?\.root$")
    return sorted(x for x in (os.listdir(outdir) if os.path.isdir(outdir) else [])
                  if x not in ours and ending.sub("", x) in stems)


def on_eos(path):
    return "root://eosuser.cern.ch/" + path if path.startswith("/eos/user/") else path


def remove_old_packages(keep):
    """Remove packages of an earlier release that are over a day old and that no job in the queue needs."""
    old = [x for x in glob.glob(os.path.join(os.path.dirname(keep), RELEASE + "_*.tgz"))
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
    sandbox = os.path.join(args.outbase, "sandbox", "%s_%s.tgz" % (RELEASE, digest.hexdigest()[:10]))
    remove_old_packages(sandbox)
    if os.path.exists(sandbox):
        return sandbox, False
    os.makedirs(os.path.dirname(sandbox), exist_ok=True)
    part = sandbox + ".part"
    run_quiet(["tar", "czf", part, "--exclude=.git", "--exclude=tmp", "--exclude=*.root", "--exclude=*.log",
               "-C", os.path.dirname(args.cmssw), os.path.basename(args.cmssw)], os.path.join(workdir, "sandbox.log"))
    os.rename(part, sandbox)
    return sandbox, True


def submit_batch(tasks, cfg, worker, args, workdir, steps):
    if not workdir.startswith("/afs/"):
        sys.exit("\nHTCondor at CERN needs its submit directory on AFS: use -workdir /afs/...")
    sandbox, new = pack_release(args, workdir)
    os.makedirs(os.path.join(workdir, "log"), exist_ok=True)
    with open(os.path.join(workdir, "tasks.txt"), "w") as f:
        for t in tasks:
            f.write("%s %d %d %s\n" % (t["input"], t["first"], t["maxevents"], on_eos(t["output"])))
    for d in {os.path.dirname(t["output"]) for t in tasks}:
        os.makedirs(d, exist_ok=True)
    jdl = os.path.join(workdir, "A1.sub")
    # The names of the queue variables must not be HTCondor commands: "input" would be taken as
    # the standard input file, and the MiniAOD would be copied to the node before the job starts.
    with open(jdl, "w") as f:
        f.write("""universe = vanilla
executable = %s
arguments = %s $(minifile) $(firstevent) $(nevents) $(nanofile) %d
environment = "SANDBOX=%s A1_REPORT=200"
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
queue minifile, firstevent, nevents, nanofile from tasks.txt
""" % (worker, os.path.basename(cfg), args.threads, on_eos(sandbox), cfg, args.proxy,
            args.threads, MEMORY * args.threads, args.hours * 3600))
    steps.done("done, software package %s" % ("made" if new else "reused"))
    cluster = None
    if args.submit:
        p = subprocess.run(["condor_submit", "A1.sub"], cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        found = re.search(r"submitted to cluster (\d+)", p.stdout)
        if p.returncode != 0 or not found:
            sys.exit("condor_submit failed in %s:\n%s" % (workdir, p.stdout.strip()))
        cluster = found.group(1)
    rows = [("Status", "SUBMITTED to HTCondor, cluster %s; the output files come when the jobs end" % cluster if cluster else
             "ONLY PREPARED, NOT SUBMITTED: no event is processed yet"),
            ("Jobs", "%d jobs, up to %d events each" % (len(tasks), max(t["events"] for t in tasks))),
            ("Each job", "%d core, %d MB memory, at most %d h, 2 retries if it fails" % (
                args.threads, MEMORY * args.threads, args.hours)),
            ("Software", "%s (%.0f MB)" % (sandbox, os.path.getsize(sandbox) / 1e6)),
            ("Job folder", near(workdir) + "/   (A1.sub, tasks.txt, log/)")]
    if cluster:
        rows += [("Follow", "python3 %s -status   (Ctrl-C closes the view, the jobs continue)" % near(
                    os.path.abspath(sys.argv[0]))),
                 ("Cancel", "condor_rm %s" % cluster)]
    else:
        rows += [("Submit", "(cd %s && condor_submit A1.sub)" % near(workdir))]
    return rows, cluster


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
    jobs = [dict(state="IDLE", since=None, start=None, detail="") for _ in range(njobs)]
    if not os.path.exists(log):
        return jobs
    job = None
    with open(log, errors="replace") as f:
        for line in f:
            m = re.match(r"(\d{3}) \(\d+\.(\d+)\.\d+\) (\S+ \d\d:\d\d:\d\d)", line)
            if m:
                job = jobs[int(m.group(2))] if m.group(1) in names else None
                if job is not None:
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


def running_events(cluster, number):
    """Events that a running job has processed, from the end of its live log on the batch node."""
    try:
        p = subprocess.run(["condor_tail", "-stderr", "-maxbytes", "30000", "%s.%d" % (cluster, number)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.findall(r"Begin processing the (\d+)\w\w record", p.stdout.decode(errors="replace"))
    return int(found[-1]) - 1 if found else None


def progress(cluster, tasks, jobs, readings):
    """Events processed by each running job: {job: events}, and whether some are estimates.
    To stay light, one refresh reads the logs of at most TAILS jobs, in turn. The other jobs are
    estimated from their last reading or from the mean speed. readings is kept between refreshes."""
    clock = time.time()
    running = [n for n, j in enumerate(jobs) if j["state"] == "RUNNING"]
    chosen = sorted(running, key=lambda n: readings[n][0] if n in readings else 0)[:TAILS]
    for n in chosen:
        events = running_events(cluster, n)
        if events is not None:
            readings[n] = (clock, events, max(1, clock - jobs[n]["since"]))
        elif n in readings:
            when, old, runtime = readings[n]   # no answer: go on from the last reading, at the same speed
            readings[n] = (clock, old * (1 + (clock - when) / runtime), runtime + clock - when)
    speeds = [readings[n][1] / readings[n][2] for n in running if n in readings]
    mean = sum(speeds) / len(speeds) if speeds else 0
    now = {}
    for n in running:
        if n in readings:
            when, events, runtime = readings[n]
            now[n] = events + (clock - when) * events / runtime
        else:
            now[n] = 0 if n in chosen else mean * (clock - jobs[n]["since"])
        now[n] = min(now[n], 0.99 * tasks[n]["events"])
    return now, len(running) > len(chosen)


def run_start(workdir, log):
    """When the A1 command of a batch run was started, or, if its jobs were submitted by hand
    later, when they were submitted."""
    with open(os.path.join(workdir, "tasks.json")) as f:
        info = json.load(f)
    if info["options"]["submit"]:   # runs made before "started" was stored: time in the folder name
        return info.get("started") or time.mktime(time.strptime(workdir[-15:], "%Y%m%d_%H%M%S"))
    with open(log) as f:
        return log_time(re.match(r"\S+ \S+ (\S+ \S+)", f.readline()).group(1))


def status_lines(workdir, log, tasks, readings, name=True):
    cluster = os.path.basename(log)[:-len(".log")]
    jobs = job_states(log, len(tasks))
    answered = ask_condor(cluster, jobs)
    count = collections.Counter(j["state"] for j in jobs)
    done = sum(t["events"] for t, j in zip(tasks, jobs) if j["state"] == "DONE")
    total = sum(t["events"] for t in tasks)
    now, estimated = progress(cluster, tasks, jobs, readings) if answered else ({}, False)
    done += sum(now.values())
    top = []
    bottom = ("cluster %s:  " % cluster if name else "") + "%s job%s, %s%.1f%% events done" % (
        ", ".join("%d/%d %s" % (count[k], len(tasks), k) for k in (
            "RUNNING", "IDLE", "HELD", "SUSPENDED", "DONE", "FAILED", "REMOVED") if count[k]),
        "" if len(tasks) == 1 else "s", "~" if estimated else "", 100.0 * done / total)
    if not answered:
        bottom += "   (from the job log, condor_q does not answer)"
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
                "%.1f MB" % (os.path.getsize(t["output"]) / 1e6) if os.path.exists(t["output"]) else "NO OUTPUT FILE")
        lines.append("%-2d %-9s %s  %s" % (n, j["state"], text, os.path.basename(t["output"])))
        if j["detail"]:
            lines.append("    " + j["detail"][:160])
        if j["state"] == "FAILED":
            lines.append("    see " + near(os.path.join(workdir, "log", "%s.%d.err" % (cluster, n))))
    if lines:
        top += table_lines([("Each job" if len(tasks) <= 10 else "Problems", lines)])
    ended = count["DONE"] + count["FAILED"] + count["REMOVED"] == len(tasks)
    if not ended:
        return top + [banner(bottom)], ended
    last = max(j["since"] for j in jobs)
    bottom += ", at %s after %s" % (time.strftime("%H:%M:%S", time.localtime(last)), words(last - run_start(workdir, log)))
    return top + [("--[end]" + "-" * 6 + " %s " % bottom).ljust(WIDTH, "-")], ended


def show_status(workdir, log, tasks, every, name=True):
    """Print the state of the jobs, with the cluster number if name is set; on a terminal, refresh it in place until all jobs have ended."""
    readings = {}
    lines, ended = status_lines(workdir, log, tasks, readings, name)
    if not sys.stdout.isatty() or not every or ended:
        print("\n".join(lines))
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
            lines, ended = status_lines(workdir, log, tasks, readings, name)
    except KeyboardInterrupt:
        print("\nView closed, the jobs continue. To see them again: python3 %s -status" % near(os.path.abspath(sys.argv[0])))
    finally:
        if keep:
            termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, keep)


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
            jobs = job_states(events[0], len(tasks))
            if any(j["state"] != "DONE" for j in jobs):
                continue
            times = [round((j["since"] - (j["start"] or j["since"])) / 60.0) for j in jobs]
            minutes = "%d-%d min/job" % (min(times), max(times))
            logs = glob.glob(os.path.join(folder, "log", "*.out"))
        else:
            logs = [os.path.join(folder, "task_%d.log" % i) for i in range(len(tasks))]
        text = ""
        for x in logs:
            if os.path.exists(x):
                with open(x, errors="replace") as f:
                    text += f.read()
        if text.count("\nwritten: ") < len(tasks) or not all(os.path.exists(t["output"]) for t in tasks):
            continue
        peak = [int(x) for x in re.findall(r"peak memory: (\d+) MB", text)]
        size = sum(os.path.getsize(t["output"]) for t in tasks) / 1e6
        head = "" if os.path.exists(book) else "# Finished A1 runs: time, mode, cluster, sample, events, files, output size, time, memory, folder\n"
        with open(book, "a") as f:
            f.write(head + "  ".join(x for x in (
                "%s-%s-%s %s:%s" % (m.group(3)[:4], m.group(3)[4:6], m.group(3)[6:], m.group(4)[:2], m.group(4)[2:4]),
                m.group(2), cluster, info["dataset"], "%d events" % sum(t["events"] for t in tasks),
                "%d files" % len(tasks), "%.0f MB" % size, minutes, "peak %d MB" % max(peak) if peak else "",
                os.path.dirname(tasks[0]["output"])) if x) + "\n")
        shutil.rmtree(folder)


def last_batch_run(args, year):
    logs = glob.glob(os.path.join(args.workdir, "%s_batch_*" % year, "log", "*.log"))
    if not logs:
        sys.exit("No open batch run of %s in %s; finished runs are in A1_runs.txt" % (year, near(args.workdir)))
    log = max(logs, key=lambda x: int(os.path.basename(x)[:-len(".log")]))
    workdir = os.path.dirname(os.path.dirname(log))
    with open(os.path.join(workdir, "tasks.json")) as f:
        return workdir, log, json.load(f)["tasks"]


def write_crab(dataset, is_data, cfg, args, workdir, year, steps):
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
config.Data.outLFNDirBase = '/store/user/%s/tt1lWcb_Nano/%s'
config.Site.storageSite = '%s'
""" % (name[:100], cfg, dataset, args.events_per_job or 20000, getpass.getuser(), os.path.join(args.tag, year), args.crab_site))
    steps.done()
    print("NOTHING SUBMITTED. CRAB configuration: %s" % path)
    if is_data:
        print("Add config.Data.lumiMask (golden JSON) before submitting data.")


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
    ap.add_argument("-events", type=int, metavar="N", help="total number of events (default: all)")
    ap.add_argument("-where", choices=["local", "batch", "grid"], default="local",
                    help="local = here on lxplus (default), batch = HTCondor, grid = CRAB")
    ap.add_argument("-submit", action="store_true", help="batch: really submit the jobs")
    ap.add_argument("-status", action="store_true", help="show the state of the last submitted batch run")
    ap.add_argument("-watch", type=float, default=15, metavar="S",
                    help="refresh the state of the batch jobs every S seconds, 0 = show it once (default 15)")
    ap.add_argument("-sample", default="TTToSemiLeptonic_Vcb_TuneCP5_13TeV-powheg-pythia8",
                    help="primary dataset name or full DAS name (default: the signal)")
    ap.add_argument("-file", metavar="TEXT", help="use only MiniAOD files whose name contains TEXT")
    ap.add_argument("-part_scores", choices=["selected", "all"], default="all",
                    help="store all 316 GloParT v2 scores (default) or the 37 that Youpeng stores")
    ap.add_argument("-events_per_job", type=int, default=PART,
                    help="batch and grid: events per job, 0 = one job per file (default %d)" % PART)
    ap.add_argument("-tag", default="", help="extra output folder, to keep a second version (default: none)")
    ap.add_argument("-threads", type=int, default=1)
    ap.add_argument("-hours", type=int, default=8, help="batch: maximum run time per job")
    ap.add_argument("-force", action="store_true", help="local: allow more than %d events" % LOCAL_LIMIT)
    ap.add_argument("-outbase", default=eos + "/tt1lWcb_Nano", help="where the Nano files go")
    ap.add_argument("-workdir", default=os.path.join(here, "A1_jobs"), help="configurations and logs")
    ap.add_argument("-cmssw", default="%s/cmssw_areas/%s" % (eos, RELEASE), help="built release")
    ap.add_argument("-proxy", default=os.path.expanduser("~/private/x509up_cms"))
    ap.add_argument("-crab_site", default="T3_CH_CERNBOX")
    args = ap.parse_args()
    if args.events is not None and args.events <= 0:
        ap.error("-events must be positive; leave it out for all events")
    if args.events_per_job < 0:
        ap.error("-events_per_job cannot be negative")
    if args.where == "local":
        args.events_per_job = 0
    args.proxy, args.workdir = os.path.abspath(args.proxy), os.path.abspath(args.workdir)
    return args


def main(year, doc=None):
    args = parse(year, doc)
    if args.status:
        return show_status(*last_batch_run(args, year), every=args.watch)
    close_runs(args)
    steps = Steps()

    if not os.path.isdir(os.path.join(args.cmssw, "src/PhysicsTools/NanoTuples")):
        sys.exit("\nNanoTuples is not built in %s" % args.cmssw)
    hours = check_proxy(args.proxy)
    os.environ["X509_USER_PROXY"] = args.proxy
    print(banner("Grid proxy OK, valid for %.0f h" % hours), flush=True)

    dataset = pick_dataset(args.sample, year)
    is_data = dataset.endswith("/MINIAOD")
    every = list_files(dataset)
    files = [f for f in every if not args.file or args.file in f["name"]]
    if not files:
        sys.exit("\nno file matches '%s'" % args.file)
    primary, processed, _ = dataset.split("/")[1:]
    campaign, conditions = processed.split("-", 1)
    sample = short_name(primary)
    if is_data:
        sample += "_" + campaign
    outdir = os.path.join(args.outbase, args.tag, year, "Data" if is_data else "MC")
    ids = file_ids(every)
    tasks = make_tasks(files, args, outdir, sample, ids)
    total = sum(t["events"] for t in tasks)
    sites = list_sites(dataset)

    gb = sum(f["size"] for f in every) / 1e9
    inputs = sorted({t["input"] for t in tasks})
    scores = "GloParT v2: %s" % ("all 316 scores" if args.part_scores == "all" else "37 of 316 scores")
    full = ["%s (all files)" % name for name, n, ok in sites if ok]
    part = ["%s (%d)" % (name, n) for name, n, ok in sites if not ok]
    if len(part) > 4:
        part = part[:4] + ["%d more sites" % (len(part) - 4)]
    index = {REDIRECTOR + f["name"]: i for i, f in enumerate(every, 1)}
    used = [every[index[name] - 1] for name in inputs]
    used_gb, used_events = sum(f["size"] for f in used) / 1e9, sum(f["events"] for f in used)
    mb = (KB_PER_EVENT[args.part_scores] * total + KB_PER_FILE * len(tasks)) / 1e3
    if args.where == "local":
        eta = OVERHEAD + total / SPEED
        eta = "%s, ready at %s" % (words(eta), time.strftime("%a %d %b %H:%M", time.localtime(time.time() + eta)))
    else:
        longest = max(t["events"] for t in tasks) if args.where == "batch" else args.events_per_job or 20000
        low, high = longest / SPEED / 60 + 1, longest / SPEED_BATCH / 60 + 1
        all_jobs = total / SPEED_BATCH / 60 + len(tasks)
        eta = "%.0f to %.0f min per job once it starts, up to %s of CPU in total" % (
            low, high, "%.0f min" % all_jobs if all_jobs < 120 else "%.0f hours" % (all_jobs / 60))
    whole = sum(f["events"] for f in every)
    percent = 100.0 * total / whole
    share = "%d of %s events (%s%%)" % (
        total, events_text(whole), "%.0f" % percent if percent >= 10 else "%.2g" % percent)
    others = other_outputs(tasks, outdir, sample, ids) if args.where != "grid" else []
    exist = sum(os.path.exists(t["output"]) for t in tasks) if args.where != "grid" else 0
    print(("[  A1  MiniAODv2 -> custom NanoAODv9   %s   %s  ]" % (year, args.where)).center(WIDTH, "-"))
    table([
         ("Release", RELEASE),
         ("Sample", "%s   (choose with -sample)" % primary),
         ("Campaign", campaign),
         ("Conditions", conditions),
         ("On disk at", [", ".join(full) or "no site has all files"] + (["partly: " + ", ".join(part)] if part else [])),
         ("This run", "%s, %d of %d files (%.2f GB each, %.0f GB in total)" % (
             share, len(inputs), len(every), gb / len(every), gb)),
         ("Input file", "%d/%d: %s%s" % (index[inputs[0]], len(every), os.path.basename(inputs[0]),
                                         "" if len(inputs) == 1 else " and %d more" % (len(inputs) - 1))),
         ("Input size", "%.2f GB, %d events, %.0f kB per event" % (used_gb, used_events, 1e6 * used_gb / used_events)),
         ("Read through", REDIRECTOR),
         ("Variables", "%s, %s" % ("counted at the end" if is_data else "about %d" % BRANCHES_MC[args.part_scores], scores)),
    ] + ([] if args.where == "grid" else [
        ("Output folder", outdir + "/"),
        ("Output file", "%s%s" % (os.path.basename(tasks[0]["output"]),
                                  "" if len(tasks) == 1 else " and %d more" % (len(tasks) - 1))),
        ("Output size", "about %s" % ("%.0f MB" % mb if mb < 1000 else "%.1f GB" % (mb / 1e3)))])
        + ([("Warning", "%d of %d output files exist and will be replaced" % (exist, len(tasks)))] if exist else [])
        + ([("Warning", ["%d file%s from another split of the same MiniAOD in this folder: do not use both," % (
                len(others), "" if len(others) == 1 else "s"),
                         "the same events may count twice (%s%s)" % (others[0], "" if len(others) == 1 else ", ...")])] if others else []))
    print(banner("ETA  ~ " + eta), flush=True)
    if args.where == "local" and total > LOCAL_LIMIT and not args.force:
        sys.exit("\nSTOPPED: %d events would take about %s here on lxplus, which is shared.\n"
                 "  Test:       add  -events 1000\n  Everything: add  -where batch\n"
                 "  Really run it here:  add  -force" % (total, words(total / SPEED)))

    workdir = os.path.join(args.workdir, "%s_%s_%s" % (year, args.where, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(workdir)

    steps.begin("Write the cmsRun configuration")
    cfg = make_config(year, is_data, args, workdir)
    with open(os.path.join(workdir, "tasks.json"), "w") as f:
        json.dump({"dataset": dataset, "started": steps.start, "options": vars(args), "tasks": tasks}, f, indent=1)
    steps.done("%s" % near(workdir))

    if args.where == "grid":
        steps.begin("Write the CRAB configuration")
        write_crab(dataset, is_data, cfg, args, workdir, year, steps)
        return
    if not args.tag:
        link_output(outdir, "Nano_%s_%s" % (year, "Data" if is_data else "MC"))
    output_rows = [("Output folder", outdir + "/")]
    worker = os.path.join(workdir, "worker.sh")
    with open(worker, "w") as f:
        f.write(WORKER.replace("@CONTAINER@", CONTAINER).replace("@ARCH@", ARCH)
                .replace("@RELEASE@", RELEASE).replace("@CMSSW@", args.cmssw))
    os.chmod(worker, 0o755)
    if args.where == "batch":
        steps.begin("Prepare %d batch job%s" % (len(tasks), "" if len(tasks) == 1 else "s"))
        rows, cluster = submit_batch(tasks, cfg, worker, args, workdir, steps)
        table(rows)
        if cluster and args.watch and sys.stdout.isatty():
            show_status(workdir, os.path.join(workdir, "log", cluster + ".log"), tasks, args.watch, name=False)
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
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [("Status", "OK, all %d events are in the output" % total if all(good) else
             "INCOMPLETE: %d of %d files are good" % (sum(good), len(good))),
            ("Events", share),
            ("Variables", "%s, %s" % (results[0].get("branches", "?"), scores)),
            output_rows[0],
            ("Output file", [("" if ok else "BAD  ") + os.path.basename(t["output"]) for t, ok in zip(tasks, good)]),
            ("Output size", "%.1f MB, %.2f kB per event" % (made / 1e6, made / 1e3 / max(1, done))),
            ("Speed", "%.1f events/s, start-up included" % (done / max(1, sum(res["seconds"] for res in results)))),
            ("Logs", near(workdir) + "/")]
    if all(good):
        rows.append(("Next", "python3 %s %s" % (near(os.path.join(here, "A2_Compare_Nano.py")), tasks[0]["output"])))
    table(rows)
    rule("end", words(time.time() - steps.start))
    if not all(good):
        sys.exit(1)
