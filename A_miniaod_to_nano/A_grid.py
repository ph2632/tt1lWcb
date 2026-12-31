"""Step 01 on the CMS grid (-where grid): one CRAB task per sample. Used by A_core.py.

CRAB splits the sample itself and runs every job at a site that holds its MiniAOD. A job runs cmsRun, then the same steps
as a batch job (HLT flags, sums over all events, cuts of step B). Each job writes one complete Nano file with its own sums,
so nothing has to be joined: <sample>_<job>.root.
-status also takes care of jobs that failed for good or hang, see rescue(). -status -close ends an MC sample without its last jobs.
"""
import collections
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import A_core as core

CRAB = "/cvmfs/cms.cern.ch/common/crab"
JOB_HOURS = 2.0         # wanted length of a job: longer means fewer files, shorter means an earlier end of the last job
MAX_JOBS = 9000         # per sample; CRAB takes at most 10000
MAX_EVENTS = 500000     # per job, up to 15 MiniAOD files: a failed job then loses less
MEMORY = 2500           # MB; batch jobs peaked at 1.8 to 2.0 GB, and CRAB's default of 2000 leaves no room
CALLS = 4               # crab status calls at the same time
REFRESH = 300           # s; with -watch, CRAB is not asked more often
# -status sends jobs that failed for good, or hang, to batch if there are at most so many in a sample
MAX_BATCH = 50
COPY_GB = 60            # these jobs first copy their MiniAOD files to the batch node, if they are not larger than this
HANG = 4 * 3600         # s that the last jobs of a sample may wait or run; normal are 1 to 2 h
LONG = 600              # minutes that a job may run at least; at Pisa and Wisconsin some need over 5 h (28 Dec 2026)
AVOID = ["T3_UK_ScotGrid_GLA", "T2_BR_SPRACE"]   # could not open its input files, 28 Dec 2026; CMSSW crashes at the start (73 failed jobs of 2016APV), 29 Dec
NOT_NEEDED = ["ttHToTauTau_M125"]   # failed jobs are not repeated (contained in ttHToNonbb)
CLOSE_LOSS = 0.02       # -close: a sample may lose at most this part of its events
GLOBAL = "root://cms-xrd-global.cern.ch/"   # finds a copy at any site
TEST_JOBS = 5           # a run with -events is split into about this many jobs
# s per event, measured in CRAB jobs on 27 Dec 2026: every event read (QCD_HT700to1000, 0.0043 with 0.03% kept), and
# for each event in the final file (ttW, 0.069 with 12.8% kept, includes the events that only pass the early cuts)
READ, KEPT = 0.0045, 0.5
READ_DATA = 0.002       # data: 0.0053 in all on 28 Dec 2026, with 0.6 to 1% of the events kept
FULL = 0.26             # s per event without skim: 2017 signal on batch
START_UP = 150          # s per job outside the event loop, same tests
# /eos/user/a/agapitos and /eos/cms/store/user/agapitos; both are /store/user/agapitos for CRAB
SITES = {"cern": "T3_CH_CERNBOX", "cms": "T2_CH_CERN"}
LOGIN_DAYS = 10         # crab_login() stores a credential for 30 days; a recall from tape can take 15, and CRAB wants 5 more

# CRAB runs this in the CMSSW environment. It must end with code 0: CRAB takes errors from FrameworkJobReport.xml.
JOB = r"""#!/bin/bash
fail() { python grid_report.py fail "$1" "$2"; exit 0; }
START=$(date +%s)
echo "host $(hostname)  site ${GLIDEIN_CMSSite:-?}  cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
cmsRun -j FrameworkJobReport.xml -p PSet.py
CODE=$?
if [ $CODE = 134 ] || [ $CODE = 139 ]; then   # cmsRun crashes in 1 of ~200 jobs, not at the same event; CRAB does not repeat it
    echo "cmsRun crashed with code $CODE after $(( $(date +%s) - START )) s, once more"
    rm -f FrameworkJobReport.xml nano.root all_events.root
    cmsRun -j FrameworkJobReport.xml -p PSet.py
    CODE=$?
fi
echo "cmsRun exit code $CODE, wall time $(( $(date +%s) - START )) s"
[ $CODE = 0 ] || fail $CODE "cmsRun failed"
if [ -n "@TRIM@" ]; then
    python A_variables.py nano.root trimmed.root @TRIM@ || fail 80001 "A_variables.py failed"
    mv trimmed.root nano.root
fi
if [ -f all_events.root ]; then   # it stays: CRAB looks for every file named in the report
    python A_skim.py nano.root all_events.root || fail 80002 "A_skim.py failed"
fi
export A1_DATASET=@PRIMARY@
export A1_YEAR=@YEAR@
python grid_report.py finish nano.root @OUTPUT@ || fail 80003 "the Nano file is not complete"
echo "job wall time $(( $(date +%s) - START )) s"
"""

# Python 2, in the job
REPORT = r"""
from __future__ import print_function
import os, re, shutil, sys

XML = "FrameworkJobReport.xml"

def fail(code, text):
    # CRAB takes the first FrameworkError of the report as the exit code of the job
    code = int(code)
    report = open(XML).read() if os.path.exists(XML) else ""
    if "<FrameworkError " in report:   # the one of cmsRun says more, for example 8020: file not opened
        print("FAILED: %s (%d)" % (text, code))
        return
    if "<FrameworkJobReport>" not in report or "</FrameworkJobReport>" not in report:
        report = "<FrameworkJobReport>\n</FrameworkJobReport>\n"
    error = '<FrameworkError ExitStatus="%d" Type="A1">\n<![CDATA[\n%s\n]]>\n</FrameworkError>\n' % (code, text)
    with open(XML, "w") as f:
        f.write(report.replace("<FrameworkJobReport>\n", "<FrameworkJobReport>\n" + error, 1))
    print("FAILED: %s (%d)" % (text, code))

def count(path):
    # events kept, events read, generated events in the Runs tree (0 for data)
    import ROOT
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % path)
    runs, generated = f.Get("Runs"), 0
    if runs.GetBranch("genEventCount"):
        for entry in runs:
            generated += entry.genEventCount
    kept, read = f.Get("Events").GetEntries(), f.Get("allEvents")
    result = kept, int(read.GetBinContent(1)) if read else kept, generated
    f.Close()
    return result

def finish(nano, output):
    found = count(nano)
    read = sum(int(x) for x in re.findall(r"<EventsRead>\s*(\d+)\s*</EventsRead>", open(XML).read()))
    if found[1] != read:
        sys.exit("cmsRun read %d events, the sums have %d" % (read, found[1]))
    if os.path.exists("skim_core.py") and found[0]:   # without any event the file is empty already
        sys.path.insert(0, os.getcwd())
        import skim_core
        skim_core.skim(nano, output, {"needed": "needed.txt", "dataset": os.environ["A1_DATASET"], "year": os.environ["A1_YEAR"]})
        left = count(output)
        if left[1:] != found[1:]:
            sys.exit("after the skim (kept, read, generated) = %s, before %s" % (left, found))
    else:
        shutil.copy(nano, output)
        left = found
    print("output: %d events read, %d kept, %.1f MB" % (read, left[0], os.path.getsize(output) / 1e6))

if __name__ == "__main__":
    if sys.argv[1] == "fail":
        fail(sys.argv[2], sys.argv[3])
    else:
        finish(sys.argv[2], sys.argv[3])
"""

# Python 2 in the CMSSW environment: files, damaged files and events read of a finished sample, from its Nano files on EOS.
# crab report cannot tell: it gives no number of events when two jobs share a MiniAOD file, which is the normal case.
COUNT = r"""
import glob, os, re, sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
files = [x for x in glob.glob(sys.argv[1] + "/*/*/*.root") if re.search("/%s_\d+[.]root$" % re.escape(sys.argv[2]), x)]
bad = read = 0
if sys.argv[3:] == ["clean"]:   # -close: what failed copies left
    for path in [x for x in files if not os.path.getsize(x)]:
        os.remove(path)
        files.remove(path)
for path in files:
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered) or not f.Get("Events"):
        bad += 1
        continue
    h = f.Get("allEvents")   # not there without skim
    read += int(h.GetBinContent(1)) if h else f.Get("Events").GetEntries()
    f.Close()
print("COUNTED %d files, %d bad, %d events" % (len(files), bad, read))
"""

# One CRAB job on batch, from the folder that crab preparelocal writes: same files, lumi sections, code and file name.
# The MiniAOD files are copied to the node first: reading them over the network took 10 h and more, with the copy 2 h (30 Dec 2026).
RESCUE = r"""#!/bin/bash
# usage: rescue.sh <job> <archive on EOS> <file on EOS> <output of the job> <maximum minutes of one try>
if [ "$IN_EL7" != "1" ]; then
    export IN_EL7=1
    exec @CONTAINER@ --command-to-run /bin/bash "$0" "$@"
fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/A1_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
get() {   # one MiniAOD file; right if size and checksum are those of DAS (sums.txt: adler32, size, name)
    read -r SUM SIZE NAME < <(grep " $1\$" job/sums.txt); FILE=in/$(basename "$1")
    [ -n "$SIZE" ] || return 1
    for SERVER in $PLACES $PLACES; do
        timeout 1800 xrdcp -s -f "root://$SERVER/$1" "$FILE" 2> /dev/null
        [ "$(stat -c %s "$FILE" 2> /dev/null)" = "$SIZE" ] && [ $((16#$(xrdadler32 "$FILE" | cut -d' ' -f1))) = $((16#$SUM)) ] && return 0
        sleep 30
    done
    echo "no good copy: $1"; return 1
}
export -f get
export PLACES="cms-xrd-global.cern.ch xrootd-cms.infn.it"
[ $(($1 % 2)) = 0 ] || PLACES="xrootd-cms.infn.it cms-xrd-global.cern.ch"
for TRY in 1 2; do
    rm -rf job
    xrdcp -s -f "$2" job.tgz && tar xzf job.tgz || exit 1
    echo "try $TRY on $(hostname), $(date)"
    LIST=job/job_input_file_list_$1.txt
    if [ $TRY = 1 ] && [ -s job/sums.txt ]; then
        mkdir in
        grep -o '/store/[^"]*root' $LIST | xargs -P 3 -I{} bash -c 'get {}' && COPIED=1 || rm -rf in
        echo "copies on this node: ${COPIED:-no, reading over the network}, $(date)"
    fi
    [ -n "$COPIED" ] && sed -i -E "s#\"[^\"]*/store/[^\"]*/([^/\"]+\.root)\"#\"file:$WORK/in/\1\"#g" $LIST
    (cd job && timeout $((60 * $5)) env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin X509_USER_PROXY="$X509_USER_PROXY" \
        bash -c "source /cvmfs/cms.cern.ch/cmsset_default.sh; bash run_job.sh $1") 2>&1 | tail -n 200
    CODE=$(cat job/jobReport.exitCode.txt 2> /dev/null)
    echo "exit code of the job: ${CODE:-none}"
    [ "$CODE" = 0 ] && [ -s "job/$4" ] && break
    [ $TRY = 1 ] || exit 1
    sleep 60
done
SERVER=${3%%//eos/*}
FILE=/eos/${3#*//eos/}
xrdcp -s -f -p --cksum adler32 "job/$4" "$3.part" || exit 1
xrdfs "$SERVER" rm "$FILE" 2> /dev/null   # what a failed copy of CRAB may have left
xrdfs "$SERVER" mv "$FILE.part" "$FILE" && echo "written: $3"
"""

RESCUE_SUB = """universe = vanilla
executable = %(folder)s/rescue.sh
priority = 10
arguments = $(job) %(archive)s $(target) %(output)s %(minutes)d
transfer_output_files = ""
should_transfer_files = YES
use_x509userproxy = true
x509userproxy = %(proxy)s
MY.SendCredential = True
request_memory = 3000
%(disk)s+MaxRuntime = %(seconds)d
max_retries = 1
max_materialize = 15
output = $(ClusterId).$(ProcId).out
error = $(ClusterId).$(ProcId).err
log = $(ClusterId).log
queue job, target from (
%(queue)s
)
"""

CONFIG = """from CRABClient.UserUtilities import config
config = config()
config.General.requestName = %(request)r
config.General.workArea = %(area)r
config.General.transferLogs = False
config.JobType.pluginName = 'Analysis'
config.JobType.psetName = %(pset)r
config.JobType.scriptExe = %(script)r
config.JobType.inputFiles = %(files)r
config.JobType.disableAutomaticOutputCollection = True
config.JobType.outputFiles = [%(output)r]
config.JobType.sendExternalFolder = True   # our onnxruntime libraries
config.JobType.maxMemoryMB = %(memory)d
config.JobType.maxJobRuntimeMin = %(minutes)d
config.Data.inputDataset = %(dataset)r
config.Data.splitting = 'EventAwareLumiBased'
config.Data.unitsPerJob = %(per_job)d
%(limit)sconfig.Data.publication = False
config.Data.outLFNDirBase = %(lfn)r
config.Data.outputDatasetTag = %(tag)r
config.Site.storageSite = %(site)r
config.Site.blacklist = %(avoid)r
"""


def plan(sample, args):
    """What one CRAB task will do."""
    whole = sample["das_events"]
    events = min(args.events or whole, sum(f["events"] for f in sample["files"]))
    seconds = FULL if args.skim == "none" else (READ_DATA if sample["is_data"] else READ) + KEPT * core.kept_fraction(sample["name"])
    per_job = args.events_per_job or min(MAX_EVENTS, int(JOB_HOURS * 3600 / seconds))
    if args.events and not args.events_per_job:
        per_job = min(per_job, max(1000, events // TEST_JOBS))
    per_job = max(per_job, -(-events // MAX_JOBS))
    task = {"sample": sample["name"], "events": events, "lfn": "", "output": sample["name"]}
    return {"name": sample["name"], "primary": sample["primary"], "campaign": sample["campaign"], "dataset": sample["dataset"], "events": events, "whole": whole, "part": sample["part"] < 1 and not args.events,
            "per_job": per_job, "jobs": -(-events // per_job), "hours": (events * seconds + -(-events // per_job) * START_UP) / 3600,
            "minutes": int(min(1250, max(LONG, 4 * per_job * seconds / 60))), "gb": core.nano_gb([task], args)}


def in_cmssw(args, lines, folder, ask=False, year=None):
    """Run shell lines in the CMSSW environment of the container. Returns their output or, with ask (the user
    can type an answer in the terminal), the exit code. year: take the release of this period, also for -status."""
    soft, cmssw = core.software(None if args.status else args.year), args.cmssw
    if args.status and core.is_run3(year):
        soft = core.software(year)
        cmssw = os.path.join(os.path.dirname(args.cmssw), soft.area)
    number, script = tempfile.mkstemp(prefix="crab_commands_", suffix=".sh", dir=folder)   # two -status can run at the same time
    with os.fdopen(number, "w") as f:
        f.write("#!/bin/bash\nsource /cvmfs/cms.cern.ch/cmsset_default.sh\nset -e\nexport SCRAM_ARCH=%s\ncd '%s/src'\n"
                "eval \"$(scramv1 runtime -sh)\"\n[ -n \"$CMSSW_BASE\" ]   # without it crab ends with code 0\ncd '%s'\n%s\n" % (soft.arch, cmssw, folder, "\n".join(lines)))
    command = [soft.container, "--command-to-run", "/bin/bash", script]
    try:
        if ask:
            return subprocess.call(command)
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              universal_newlines=True, errors="replace").stdout
    finally:
        os.remove(script)


def crab_login(args, folder):
    """CRAB's server needs a credential of the user on myproxy.cern.ch. About once a month this asks for the passphrase of
    the grid certificate, in the terminal; the passphrase goes only to the grid tools."""
    stamp = os.path.join(args.workdir, "crab_login.txt")
    if os.path.exists(stamp) and time.time() - os.path.getmtime(stamp) < LOGIN_DAYS * 86400:
        return
    print("CRAB login, needed about once a month: type the passphrase of your grid certificate if asked.", flush=True)
    if in_cmssw(args, ["%s createmyproxy --days 30" % CRAB], folder, ask=True) != 0:
        sys.exit("CRAB login FAILED. Nothing was submitted.")
    with open(stamp, "w") as f:
        f.write("last crab createmyproxy: %s\n" % time.strftime("%Y-%m-%d %H:%M"))


def write_files(samples, plans, is_data, year, args, workdir):
    """The files of every task: cmsRun configuration, job script, helpers and CRAB configuration."""
    here = os.path.dirname(os.path.abspath(__file__))
    common = os.path.join(workdir, "files")
    os.makedirs(common)
    new, job = core.is_run3(year), JOB
    copies, trim = {"A_variables.py": "A_variables.py", "A_skim.py": "A_skim.py"}, "%s %s" % (year[:4], "data" if is_data else "mc") if args.variables == "slim" else ""
    if new:   # python 3; A_run3.py takes the place of A_variables.py
        layer = os.path.basename(core.run3.LAYER)
        copies.update({"A_variables.py": "A_run3.py", layer: layer})
        trim, job = "%s %s %s %s" % (year, "data" if is_data else "mc", args.variables, layer), JOB.replace("python ", "python3 ").replace(" -p PSet.py", " PSet.py")   # -p: not in CMSSW_15
    if args.skim == "stepB":
        copies.update({"skim_core.py": core.run3.SKIM if new else "skim_core.py", "needed.txt": "B1_branches_%s.txt" % year})
    for target, name in copies.items():
        if not os.path.exists(os.path.join(here, name)):
            sys.exit("\nMissing next to the scripts: %s" % name)
        shutil.copy(os.path.join(here, name), os.path.join(common, target))
    with open(os.path.join(common, "grid_report.py"), "w") as f:
        f.write(REPORT.lstrip())
    files = sorted(os.path.join(common, x) for x in os.listdir(common))
    with open(core.make_config(year, is_data, args, workdir)) as f:
        text = f.read()
    stamp = re.sub(r"\D", "", os.path.basename(workdir)[len(year):])   # date and time of the run
    lfn = "/".join(x for x in ("/store/user", getpass.getuser(), core.nano_folder(year), "test/" + args.tag if args.tag else "",
                               year, "Data" if is_data else "MC") if x)
    for p in plans:
        folder = os.path.join(workdir, p["name"])
        os.makedirs(folder)
        pset, script = os.path.join(folder, "nano.py"), os.path.join(folder, "job.sh")
        with open(pset, "w") as f:
            # CRAB sets the input files itself. The skim only needs the year and the sample, after OVERRIDES has run.
            named = "import os as _os\n_os.environ['A1_INPUT'] = '/store/any/%s/%s/'\n" % (p["campaign"], p["primary"])
            skim = core.preselect(year) if args.skim != "none" else ""
            if skim and text.count(skim) != 1:
                sys.exit("\nunexpected cmsRun configuration, cannot prepare it for CRAB")
            f.write((text.replace(skim, named + skim) if skim else text) +
                    "\nprocess.MessageLogger.cerr.FwkReport.reportEvery = 1000\n")
        with open(script, "w") as f:
            f.write(job.replace("@TRIM@", trim)
                    .replace("@PRIMARY@", p["primary"]).replace("@YEAR@", year).replace("@OUTPUT@", p["name"] + ".root"))
        os.chmod(script, 0o755)
        p["request"] = "%s_%s_%s" % (year, p["name"][:70], stamp)
        limit = "config.Data.totalUnits = %d\n" % p["events"] if p["events"] < p["whole"] else ""
        if args.lumi_mask:
            limit += "config.Data.lumiMask = %r\n" % args.lumi_mask
        p["config"] = os.path.join(folder, "crab_config.py")
        p["area"] = os.path.join(workdir, "crab")
        p["output"] = "%s/%s/%s" % (lfn, p["primary"], stamp)
        with open(p["config"], "w") as f:
            f.write(CONFIG % dict(p, pset=pset, script=script, files=files, output=p["name"] + ".root", memory=core.run3.MEMORY_GRID if new else MEMORY,
                                  limit=limit, lfn=lfn, tag=stamp, site=SITES[args.store], avoid=AVOID))


def run(samples, is_data, year, args, steps):
    """-where grid: print the plan, write the files, and submit with -submit."""
    if args.file:
        sys.exit("\n-file does not work with -where grid: CRAB takes the whole dataset. Use -lumi_mask with the lumi sections of the file")
    if args.lumi_mask and "://" not in args.lumi_mask:
        args.lumi_mask = os.path.abspath(args.lumi_mask)
        if not os.path.exists(args.lumi_mask):
            sys.exit("\n-lumi_mask: no such file: %s" % args.lumi_mask)
    plans = [plan(x, args) for x in samples]
    print(("[  step 1:  MiniAOD -> Nano   %s   grid  ]" % year).center(core.WIDTH, "-"))
    lines = ["%-44s %8s %7s %9s %8s" % ("", "events", "jobs", "CPU h", "GB")]
    for p in plans:
        lines.append("%-44s %8s %7d %9.0f %8.1f" % (p["name"][:44], core.events_text(p["events"]), p["jobs"], p["hours"], p["gb"]))
    if len(plans) > 1:
        lines.append("%-44s %8s %7d %9.0f %8.1f" % (("all %d samples" % len(plans), core.events_text(sum(p["events"] for p in plans))) +
                                                    tuple(sum(p[x] for p in plans) for x in ("jobs", "hours", "gb"))))
    core.table([("Setup", "%s, CRAB, %s" % (core.software(year).release, {"none": "no skim", "lepton": "early cuts before GloParT only",
                                                           "stepB": "skim: early cuts before GloParT, then the cuts of step B"}[args.skim])),
                ("Samples", lines), ("Output site", SITES[args.store])] +
               ([("Lumi mask", "%s: the numbers above are those of the whole samples" % core.near(args.lumi_mask))] if args.lumi_mask else []))
    gb, space = sum(p["gb"] for p in plans), core.free_space(args.outbase)
    if space is not None and gb > 0.9 * space and not args.force:
        sys.exit("\nSTOPPED: the output needs about %.0f GB and %.0f GB are free on EOS. Use fewer samples, or add  -force" % (gb, space))

    workdir = os.path.join(args.workdir, "%s_grid_%s" % (year, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(workdir)
    steps.begin("Write the CRAB files")
    write_files(samples, plans, is_data, year, args, workdir)
    steps.done(core.near(workdir))
    if not args.submit:
        print("NOTHING SUBMITTED. The same command with  -submit  sends the jobs.")
        return
    crab_login(args, workdir)
    for p in plans:
        steps.begin("Submit %s" % p["name"])
        log = in_cmssw(args, ["%s submit -c '%s' --proxy '%s'" % (CRAB, p["config"], args.proxy)], workdir)
        with open(os.path.join(workdir, "submit.log"), "a") as f:
            f.write(log)
        task = re.search(r"Task name:\s*(\S+)", log)
        p["task"] = task.group(1) if task else None
        with open(os.path.join(workdir, "grid.json"), "w") as f:
            json.dump({"year": year, "store": args.store, "lumi_mask": args.lumi_mask, "plans": plans}, f, indent=1)
        # the client leaves its 47 MB package behind, and AFS is nearly full
        for root, _, names in os.walk(p["area"]):
            for name in names:
                if name.endswith(".tgz"):
                    os.remove(os.path.join(root, name))
        if not task:
            sys.exit("FAILED. End of %s:\n  %s" % (core.near(os.path.join(workdir, "submit.log")), "\n  ".join(log.splitlines()[-15:])))
        steps.done()
    core.table([("Status", "submitted to CRAB"), ("Follow", "python3 %s -status" % core.near(os.path.abspath(sys.argv[0]))),
                ("Output", "%s:%s/0000/" % (SITES[args.store], plans[0]["output"]) + (" ..." if len(plans) > 1 else ""))])


def open_runs(args):
    """[(folder, information)] of the grid runs that were submitted and are not closed"""
    runs = []
    for name in sorted(os.listdir(args.workdir)) if os.path.isdir(args.workdir) else []:
        book = os.path.join(args.workdir, name, "grid.json")
        if re.match(r"\w+_grid_\d{8}_\d{6}$", name) and os.path.exists(book):
            with open(book) as f:
                info = json.load(f)
            if not info.get("closed"):
                runs.append((os.path.join(args.workdir, name), info))
    return runs


def states(text):
    """{state: jobs} from the output of crab status, for example 'finished   60.0% (3/5)'"""
    part = text[text.find("Jobs status:"):] if "Jobs status:" in text else ""
    return collections.OrderedDict((name, int(n)) for name, n in re.findall(r"^(?:Jobs status:)?\s*(\w+)\s+[\d.]+%\s+\(\s*(\d+)/\d+\)", part, re.M))


def ask_crab(runs, args):
    """{task: output of crab status} for all open samples, a few at a time in one container: a call takes ~5 s, mostly waiting."""
    open_ones = [(os.path.join(p["area"], "crab_" + p["request"]), p["task"]) for _, info in runs for p in info["plans"]
                 if p.get("task") and not p.get("complete")]
    if not open_ones:
        return {}
    folder = tempfile.mkdtemp(prefix="status_", dir=runs[-1][0])   # its own one: two -status can run at the same time
    lines = []
    for i, (project, _) in enumerate(open_ones):
        out = os.path.join(folder, str(i))
        # crab writes ~/.crab3 on every call: one such file for each call, or two calls could mix theirs
        lines += ["while [ $(jobs -rp | wc -l) -ge %d ]; do sleep 0.2; done" % CALLS,
                  "(CRAB3_CACHE_FILE='%s.cache' timeout 120 %s status -d '%s' --proxy '%s' > '%s.txt' 2>&1 || true) &" % (
                      out, CRAB, project, args.proxy, out)]
    in_cmssw(args, lines + ["wait"], folder)
    answers = {}
    for i, (_, task) in enumerate(open_ones):
        try:
            with open(os.path.join(folder, "%d.txt" % i), errors="replace") as f:
                answers[task] = f.read()
        except OSError:
            answers[task] = ""
    shutil.rmtree(folder, ignore_errors=True)
    return answers


def failed_jobs(p, workdir, args):
    text = in_cmssw(args, ["%s status -d '%s' --proxy '%s' --json" % (CRAB, os.path.join(p["area"], "crab_" + p["request"]), args.proxy)], workdir)
    found = [x for x in text.splitlines() if x.startswith("{")]
    return sorted((j for j, x in json.loads(found[0]).items() if x["State"] == "failed"), key=int) if found else []


def rescue_book(workdir, p):
    """What rescue() did for this sample: {"batch": {job: [cluster, number]}, "again": [jobs], "killed": bool}"""
    path = os.path.join(workdir, "rescue_" + p["name"], "jobs.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"batch": {}, "again": [], "killed": False}


def batch_states(workdir, p, book):
    """{job: state} of the jobs of this sample that rescue() sent to batch"""
    result, logs = {}, {}
    for job, (cluster, number) in book["batch"].items():
        if cluster not in logs:
            log, known = os.path.join(workdir, "rescue_" + p["name"], cluster + ".log"), [n for c, n in book["batch"].values() if c == cluster]
            if os.path.exists(log):   # it may also hold jobs that were sent a second time and are now in another cluster
                with open(log, errors="replace") as f:
                    known += [int(n) for n in re.findall(r"^\d{3} \(\d+\.(\d+)\.", f.read(), re.M)]
            logs[cluster] = core.job_states(log, 1 + max(known))
        result[job] = logs[cluster][number]["state"]
    return result


def failed_on_batch(workdir, p, book):
    """Jobs that failed on batch too, for example because an input file did not open: they get one more chance"""
    return [job for job, x in batch_states(workdir, p, book).items() if x == "FAILED" and job not in book.get("tried", [])]


def crab_resubmit(p, jobs, avoid, workdir, args):
    """crab resubmit for these jobs; True if the server accepted."""
    text = in_cmssw(args, ["%s resubmit -d '%s' --proxy '%s' --jobids %s --maxjobruntime %d%s" % (
        CRAB, os.path.join(p["area"], "crab_" + p["request"]), args.proxy, ",".join(jobs), max(LONG, p["minutes"]),
        " --siteblacklist " + ",".join(avoid) if avoid else "")], workdir)
    with open(os.path.join(workdir, "submit.log"), "a") as f:
        f.write(text)
    return "Please use ' crab status '" in text   # printed only then


def write_sums(p, needed, path):
    """Checksum and size of the MiniAOD files of these jobs, for their copies on the batch node. Returns the line that asks for the
    disk space; without the numbers of DAS, or for very large inputs, no file is written and the jobs read over the network."""
    try:
        sizes = {f["name"]: (f["adler32"], f["size"]) for r in core.das("file dataset=" + p["dataset"]) for f in r["file"] if f.get("adler32")}
        most = max(sum(sizes[x][1] for x in files) for files in needed) / 1e9
    except (Exception, SystemExit):
        return ""
    if most > COPY_GB:
        return ""
    with open(path, "w") as f:
        f.writelines("%s %d %s\n" % (sizes[x] + (x,)) for x in sorted({x for files in needed for x in files}))
    return "request_disk = %d\n" % (1e6 * (most + 8))   # kB


def to_batch(p, jobs, info, workdir, args):
    """Send these CRAB jobs to batch. Returns the cluster, or None."""
    folder = os.path.join(workdir, "rescue_" + p["name"])
    scratch = tempfile.mkdtemp(prefix="A1_rescue_")
    try:
        local = os.path.join(scratch, "job")
        text = in_cmssw(args, ["%s preparelocal -d '%s' --proxy '%s' --destdir '%s'" % (
            CRAB, os.path.join(p["area"], "crab_" + p["request"]), args.proxy, local)], workdir)
        try:
            # CRAB's own list of files, with addresses that work at CERN; run_job.sh takes this one before that in the archive
            with tarfile.open(os.path.join(local, "input_files.tar.gz")) as t:
                members, needed = {os.path.basename(m.name): m for m in t.getmembers()}, []
                for job in jobs:
                    name = "job_input_file_list_%s.txt" % job
                    files = t.extractfile(members[name]).read().decode()
                    needed.append(re.findall(r'/store/[^"]*\.root', files))
                    with open(os.path.join(local, name), "w") as f:
                        f.write(files.replace("/store/", GLOBAL + "/store/"))
            disk = write_sums(p, needed, os.path.join(local, "sums.txt"))
        except (OSError, KeyError, tarfile.TarError) as error:
            with open(os.path.join(workdir, "submit.log"), "a") as f:
                f.write("%s\ncrab preparelocal, %s: %r\n" % (text, p["name"], error))
            return None
        packed = shutil.make_archive(os.path.join(scratch, "packed"), "gztar", scratch, "job")
        store = os.path.join(on_disk(p, info).rsplit("/", 3)[0], "tmp", "rescue")      # <Nano folder, or that of -tag>/<year>
        os.makedirs(store, exist_ok=True)
        archive = os.path.join(store, "%s_%s.tgz" % (p["request"], time.strftime("%Y%m%d_%H%M%S")))
        shutil.copyfile(packed, archive)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # the folder of CRAB for this task: .../<date and time of the task>/0000/
    target = os.path.join(on_disk(p, info), p["task"].split(":")[0])
    queue = []
    for job in jobs:
        place = os.path.join(target, "%04d" % (int(job) // 1000))
        os.makedirs(place, exist_ok=True)
        queue.append("%s %s" % (job, core.on_eos(os.path.join(place, "%s_%s.root" % (p["name"], job)))))
    with open(os.path.join(folder, "rescue.sh"), "w") as f:
        f.write(RESCUE.replace("@CONTAINER@", core.software(info["year"]).container))
    os.chmod(os.path.join(folder, "rescue.sh"), 0o755)
    with open(os.path.join(folder, "rescue.sub"), "w") as f:
        f.write(RESCUE_SUB % {"folder": folder, "archive": core.on_eos(archive), "output": p["name"] + ".root", "proxy": args.proxy,
                              "disk": disk, "minutes": max(LONG, p["minutes"]), "seconds": 2 * 60 * max(LONG, p["minutes"]) + 3 * 3600, "queue": "\n".join(queue)})
    done = subprocess.run(["condor_submit", "rescue.sub"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    with open(os.path.join(workdir, "submit.log"), "a") as f:
        f.write(done.stdout)
    found = re.search(r"submitted to cluster (\d+)", done.stdout)
    return found.group(1) if found else None


def on_disk(p, info):
    """/store/user/<you>/... of CRAB is the area of this storage on EOS"""
    return os.path.join(core.AREAS[info["store"]][1].format(getpass.getuser()), p["output"].split("/", 4)[4])


def rescue(p, info, workdir, args, jobs, may_stop=False):
    """Jobs that failed for good (CRAB has repeated them itself where it can) go to batch if they are few. If they are many,
    CRAB repeats them once without the sites where they failed, and those that fail again go to batch. If only a few jobs are left and hang, -status says so;
    with may_stop (-resubmit) the CRAB task is stopped (single jobs cannot be), and they go to batch at the next -status.
    What is done goes to repairs.txt, of which -status shows the end; returns what else the user should know."""
    total, done = sum(jobs.values()), jobs.get("finished", 0)
    book = rescue_book(workdir, p)
    lost = jobs.get("failed", 0) + (jobs.get("killed", 0) if book["killed"] else 0) - len(book["batch"])
    lost += len(failed_on_batch(workdir, p, book))
    left = total - done - jobs.get("failed", 0) - jobs.get("killed", 0)
    tail = 0 < left <= min(MAX_BATCH, max(2, total // 20)) and not book["killed"] and not lost
    if lost <= 0 and not tail:
        return []
    folder = os.path.join(workdir, "rescue_" + p["name"])
    lock = os.path.join(folder, "lock")
    os.makedirs(folder, exist_ok=True)
    try:
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 1800:   # left by a -status that was stopped
            os.rmdir(lock)
        os.mkdir(lock)
    except OSError:
        return ["%s: another -status is working on it" % p["name"]]
    try:
        book, project = rescue_book(workdir, p), os.path.join(p["area"], "crab_" + p["request"])
        for job in failed_on_batch(workdir, p, book):
            del book["batch"][job]
            book.setdefault("tried", []).append(job)
        text = in_cmssw(args, ["%s status -d '%s' --proxy '%s' --json" % (CRAB, project, args.proxy)], workdir)
        try:
            details = json.loads(next(x for x in text.splitlines() if x.startswith("{")))
        except (StopIteration, ValueError):
            return ["%s: no details from CRAB, next -status tries again" % p["name"]]
        lost = sorted((j for j, x in details.items() if j not in book["batch"] and (
            x["State"] == "failed" or x["State"] == "killed" and book["killed"])), key=int)
        lines = []
        twice = set(lost) & set(book["again"])
        if twice and time.time() - book.get("time", 0) < 1800:   # they still look failed until CRAB takes them up: not to batch as well
            return ["%s: failed jobs were repeated on CRAB less than 30 min ago" % p["name"]]
        if len(lost) > MAX_BATCH or len(lost) + len(book["batch"]) > MAX_BATCH and not twice:
            if time.time() - book.get("time", 0) < 1800:   # CRAB needs some minutes to take them up
                return ["%s: failed jobs were repeated on CRAB less than 30 min ago" % p["name"]]
            if twice:
                return ["%s: %d jobs failed again on CRAB, too many for batch: look at the site" % (p["name"], len(lost))]
            # the sites where the jobs themselves failed; a failed copy to EOS (codes 60xxx) says nothing about the site
            own = [j for j in lost if not str((details[j].get("Error") or [""])[0]).startswith("60")]
            sites = collections.Counter(([y for y in details[j].get("SiteHistory", []) if y != "Unknown"] or ["?"])[-1] for j in own)
            avoid = sorted(set(AVOID) | {x for x, n in sites.items() if x != "?" and n >= 0.1 * len(lost)})
            try:
                copies = core.list_sites(p["dataset"])
            except SystemExit:   # DAS does not answer
                return ["%s: %d failed jobs, no answer from DAS about other sites; next -status tries again" % (p["name"], len(lost))]
            others = [x for x, _, full in copies if full and x not in avoid and re.match("T[12]_", x)]
            if not others:
                return ["%s: %d jobs failed, and the only sites with the sample are %s: not repeated" % (p["name"], len(lost), ", ".join(avoid))]
            if crab_resubmit(p, lost, avoid, workdir, args):
                book["again"] += lost
                book["time"] = time.time()
                lines.append("%s: %d failed jobs repeated on CRAB without %s" % (p["name"], len(lost), ", ".join(avoid)))
            else:
                lines.append("%s: CRAB refused to repeat %d failed jobs, see submit.log" % (p["name"], len(lost)))
        elif lost:
            cluster = to_batch(p, lost, info, workdir, args)
            if cluster:
                book["batch"].update({job: [cluster, n] for n, job in enumerate(lost)})
                lines.append("%s: %d jobs of CRAB sent to batch; to undo: condor_rm %s" % (p["name"], len(lost), cluster))
            else:
                lines.append("%s: %d failed jobs could not be sent to batch, see submit.log" % (p["name"], len(lost)))
        elif tail:
            rest = [(j, x) for j, x in details.items() if x["State"] not in ("finished", "failed", "killed")]
            # over the time since the last start or submission; a slow job may run for the time that it asked for
            over = [time.time() - max([t for t in x.get("StartTimes" if x["State"] in ("running", "transferring") else "SubmitTimes") or []
                                       if t > 0] or [time.time()]) - (max(HANG, 60 * (max(LONG, p["minutes"]) if j in book["again"] else p["minutes"])) if x["State"] == "running" else HANG)
                    for j, x in rest]
            if rest and min(over) > 0 and not may_stop:
                return ["%s: the last %d jobs hang (over %d h). To stop CRAB for this sample and send them to batch: "
                        "-year %s -status -resubmit -sample %s" % (p["name"], len(rest), HANG // 3600, info["year"], p["name"])]
            if rest and min(over) > 0:
                text = in_cmssw(args, ["%s kill -d '%s' --proxy '%s'" % (CRAB, project, args.proxy)], workdir)
                with open(os.path.join(workdir, "submit.log"), "a") as f:
                    f.write(text)
                book["killed"] = True
                lines.append("%s: the last %d jobs hang (over %d h); CRAB stopped, the next -status sends them to batch" % (
                    p["name"], len(rest), HANG // 3600))
        with open(os.path.join(folder, "jobs.json"), "w") as f:
            json.dump(book, f)
        with open(os.path.join(workdir, "repairs.txt"), "a") as f:
            f.writelines("%s  %s\n" % (time.strftime("%d %b %H:%M"), x) for x in lines)
        return []
    finally:
        os.rmdir(lock)


def count_files(p, info, workdir, args, option=""):
    """(files, damaged files, events read) of this sample on EOS; zeros if the count did not work"""
    script = os.path.join(workdir, "count.py")
    with open(script, "w") as f:
        f.write(COUNT.lstrip())
    text = in_cmssw(args, ["%s %s '%s' '%s' %s" % (
        "python3" if core.is_run3(info["year"]) else "python", script, on_disk(p, info), p["name"], option)], workdir, year=info["year"])
    found = re.search(r"COUNTED (\d+) files, (\d+) bad, (\d+) events", text)
    return [int(x) for x in found.groups()] if found else (0, 0, 0)


def write_closed(p, year, files, total):
    """The line of A1_closed_<year>.txt: events that were used and events in DAS. -join and step 02 expect the first number."""
    path, others = os.path.join(os.path.dirname(os.path.abspath(__file__)), "A1_closed_%s.txt" % year), []
    if os.path.exists(path):   # one line per sample
        with open(path) as f:
            others = [x for x in f if x.split()[:1] != [p["name"]]]
    with open(path, "w") as f:
        f.writelines(others)
        f.write("%s %d %d %d %d %s\n" % (p["name"], p["complete"], p["whole"], files, total, time.strftime("%Y-%m-%d_%H:%M")))


def close_sample(p, info, workdir, args, jobs):
    """-close: end an MC sample with the files that it has. The jobs that are left are stopped first; once none can write any
    more (at this or a later -status), the sample is marked with its real number of events, in grid.json and in
    A1_closed_<year>.txt. The sums of weights are those of the files, so the normalisation follows by itself."""
    if "/Data/" in p["output"] + "/":
        return "NOT closed: data need all files"
    total, done = sum(jobs.values()), jobs.get("finished", 0)
    book = rescue_book(workdir, p)
    if not book.get("close"):
        files, bad, read = count_files(p, info, workdir, args)
        if p["events"] < p["whole"] and not p.get("part") or info.get("lumi_mask") or read < (1 - CLOSE_LOSS) * p["events"]:
            return "NOT closed: %d of %d events, at least %.0f%% are needed" % (read, p["events"], 100 * (1 - CLOSE_LOSS))
        book["close"] = True
        folder = os.path.join(workdir, "rescue_" + p["name"])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "jobs.json"), "w") as f:
            json.dump(book, f)
        for cluster in sorted({x[0] for x in book["batch"].values()}):
            subprocess.run(["condor_rm", cluster], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if done + jobs.get("failed", 0) + jobs.get("killed", 0) < total:
            text = in_cmssw(args, ["%s kill -d '%s' --proxy '%s'" % (CRAB, os.path.join(p["area"], "crab_" + p["request"]), args.proxy)], workdir)
            with open(os.path.join(workdir, "submit.log"), "a") as f:
                f.write(text)
        return "closing: jobs stopped, the next -status in ~5 min ends it"
    if (done + jobs.get("failed", 0) + jobs.get("killed", 0) < total or
            any(x not in ("DONE", "FAILED", "REMOVED") for x in batch_states(workdir, p, book).values())):
        return "closing: waits until the last jobs have stopped"
    files, bad, read = count_files(p, info, workdir, args, "clean")
    if bad or not read:
        return "NOT closed yet: %d damaged files in %s" % (bad, on_disk(p, info))
    p["complete"], p["closed"] = read, [files, total]
    write_closed(p, info["year"], files, total)
    return "closed with %d of %d events (%.2f%% missing), %d of %d files" % (read, p["events"], max(0, 100 - 100.0 * read / p["events"]), files, total)


class View:
    """The CRAB part of -status, refreshed at most every REFRESH seconds."""

    def __init__(self, args):
        self.args, self.runs, self.asked, self.lines = args, open_runs(args), 0, []

    def look(self):
        """Lines, and True if nothing is open any more"""
        if self.runs and time.time() - self.asked > REFRESH:
            if not self.asked:
                print("Asking CRAB, up to a few minutes if jobs have to be repeated ...", flush=True)
            self.lines, self.asked = status_lines(self.runs, self.args), time.time()
            self.args.resubmit = self.args.close = False   # once, not at every refresh
        return self.lines, all(info["closed"] for _, info in self.runs)


def status_lines(runs, args):
    """One line per sample. A sample is complete when all jobs finished and its files on EOS hold all its events."""
    wanted = re.split(r"[\s,]+", " ".join(args.sample or []))
    answers = ask_crab(runs, args)
    result = []
    for workdir, info in runs:
        if info.get("closed"):
            continue
        actions = []
        result.append(core.banner("CRAB   %s   %s" % (info["year"], os.path.basename(workdir))))
        lines = ["%-40s %6s %6s %6s %6s %6s %6s" % ("", "jobs", "wait", "run", "copy", "done", "failed")]
        for p in info["plans"]:
            if p.get("complete") or not p.get("task"):
                lines.append("%-40s %s" % (p["name"][:40], (
                    "complete, %d events" % p["complete"] if not p.get("closed") else "closed, %d of %d events, %d of %d files" % (
                        p["complete"], p["whole"], p["closed"][0], p["closed"][1])) if p.get("complete") else "not submitted"))
                continue
            text = answers[p["task"]]
            jobs = states(text)
            total = sum(jobs.values())
            if not total:
                status = re.search(r"Status on the (?:CRAB server|scheduler):\s*(.+)", text)
                lines.append("%-40s %s" % (p["name"][:40], status.group(1) if status else "no answer from CRAB"))
                continue
            done, failed, running, copying = [jobs.get(x, 0) for x in ("finished", "failed", "running", "transferring")]
            line = "%-40s %6d %6d %6d %6d %6d %6d" % (p["name"][:40], total, total - done - failed - running - copying,
                                                      running, copying, done, failed)
            if args.close and info["year"] == args.year and p["name"] in wanted or rescue_book(workdir, p).get("close"):
                lines.append(line + "   " + close_sample(p, info, workdir, args, jobs))
                continue
            asked = args.resubmit and info["year"] == args.year and p["name"] in wanted
            if asked and jobs.get("failed", 0) > len(rescue_book(workdir, p)["batch"]):
                many = [x for x in failed_jobs(p, workdir, args) if x not in rescue_book(workdir, p)["batch"]]
                line += "   sent again" if many and crab_resubmit(p, many, [], workdir, args) else "   NOT sent again, see submit.log"
            elif p["name"] in NOT_NEEDED:
                line += "   not needed, nothing to do"
            else:
                actions += rescue(p, info, workdir, args, jobs, asked)
            batch = batch_states(workdir, p, rescue_book(workdir, p))
            if batch:
                line += "   on batch: %s" % ", ".join("%d %s" % (n, x.lower()) for x, n in collections.Counter(batch.values()).items())
                bad = [(job, x) for job, x in batch.items() if x in ("FAILED", "REMOVED", "HELD")]
                if bad:
                    cluster, number = rescue_book(workdir, p)["batch"][bad[0][0]]
                    actions.append("%s: job %s %s on batch, see %s" % (p["name"], bad[0][0], bad[0][1].lower(), core.near(os.path.join(
                        workdir, "rescue_" + p["name"], "%s.%d.out" % (cluster, number)))))
            if done + sum(x == "DONE" for x in batch.values()) == total:
                files, bad, read = count_files(p, info, workdir, args)
                # a test with -events ends at a lumi section; with a lumi mask the expected number is not known
                if files == total and not bad and (read == p["whole"] or read and (p["events"] < p["whole"] or info.get("lumi_mask"))):
                    p["complete"] = read
                    if p.get("part") and "/test/" not in p["output"]:
                        write_closed(p, info["year"], files, total)
                line += "   %s %d of %d events, %d of %d files%s" % ("complete," if p.get("complete") else "INCOMPLETE,", read, p["whole"],
                                                                     files, total, ", %d damaged" % bad if bad else "")
            lines.append(line)
        if os.path.exists(os.path.join(workdir, "repairs.txt")):
            with open(os.path.join(workdir, "repairs.txt")) as f:
                actions = f.read().splitlines()[-5:] + actions
        result += core.table_lines([("Samples", lines)] + ([("Repairs", actions)] if actions else []))
        info["closed"] = all(p.get("complete") or p["name"] in NOT_NEEDED for p in info["plans"])
        with open(os.path.join(workdir, "grid.json"), "w") as f:
            json.dump(info, f, indent=1)
    return result
