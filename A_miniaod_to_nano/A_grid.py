"""A1 on the CMS grid (-where grid): one CRAB task per sample. Used by A_core.py.

CRAB splits the sample itself and runs every job at a site that holds its MiniAOD. A job runs cmsRun, then the same steps
as a batch job (HLT flags, sums over all events, cuts of step B). Each job writes one complete Nano file with its own sums,
so nothing has to be joined: <sample>_<job>.root.
"""
import collections
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import A_core as core

CRAB = "/cvmfs/cms.cern.ch/common/crab"
JOB_HOURS = 2.0         # wanted length of a job: longer means fewer files, shorter means an earlier end of the last job
MAX_JOBS = 9000         # per sample; CRAB takes at most 10000
MAX_EVENTS = 500000     # per job, up to 15 MiniAOD files: a failed job then loses less
MEMORY = 2500           # MB; batch jobs peaked at 1.8 to 2.0 GB, and CRAB's default of 2000 leaves no room
CALLS = 4               # crab status calls at the same time
TEST_JOBS = 5           # a run with -events is split into about this many jobs
# s per event, measured in CRAB jobs on 27 Dec 2026: every event read (QCD_HT700to1000, 0.0043 with 0.03% kept), and
# for each event in the final file (ttW, 0.069 with 12.8% kept, includes the events that only pass the early cuts)
READ, KEPT = 0.0045, 0.5
READ_DATA = 0.02        # guess, replace it after the first data test: most data events pass the trigger, so more is read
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
import glob, re, sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
files = [x for x in glob.glob(sys.argv[1] + "/*/*/*.root") if re.search("/%s_\d+[.]root$" % re.escape(sys.argv[2]), x)]
bad = read = 0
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
"""


def plan(sample, args):
    """What one CRAB task will do."""
    whole = sum(f["events"] for f in sample["files"])
    events = min(args.events or whole, whole)
    seconds = FULL if args.skim == "none" else (READ_DATA if sample["is_data"] else READ) + KEPT * core.kept_fraction(sample["name"])
    per_job = args.events_per_job or min(MAX_EVENTS, int(JOB_HOURS * 3600 / seconds))
    if args.events and not args.events_per_job:
        per_job = min(per_job, max(1000, events // TEST_JOBS))
    per_job = max(per_job, -(-events // MAX_JOBS))
    task = {"sample": sample["name"], "events": events, "lfn": "", "output": sample["name"]}
    return {"name": sample["name"], "primary": sample["primary"], "campaign": sample["campaign"], "dataset": sample["dataset"], "events": events, "whole": whole,
            "per_job": per_job, "jobs": -(-events // per_job), "hours": (events * seconds + -(-events // per_job) * START_UP) / 3600,
            "minutes": int(min(1250, max(300, 4 * per_job * seconds / 60))), "gb": core.nano_gb([task], args)}


def in_cmssw(args, lines, folder, ask=False):
    """Run shell lines in the CMSSW environment of the el7 container. Returns their output or, with ask (the user
    can type an answer in the terminal), the exit code."""
    script = os.path.join(folder, "crab_commands.sh")
    with open(script, "w") as f:
        f.write("#!/bin/bash\nsource /cvmfs/cms.cern.ch/cmsset_default.sh\nset -e\nexport SCRAM_ARCH=%s\ncd '%s/src'\n"
                "eval \"$(scramv1 runtime -sh)\"\n[ -n \"$CMSSW_BASE\" ]   # without it crab ends with code 0\ncd '%s'\n%s\n" % (core.ARCH, args.cmssw, folder, "\n".join(lines)))
    command = [core.CONTAINER, "--command-to-run", "/bin/bash", script]
    if ask:
        return subprocess.call(command)
    p = subprocess.run(command, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, universal_newlines=True, errors="replace")
    return p.stdout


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
    copies = {"A_variables.py": "A_variables.py", "A_skim.py": "A_skim.py"}
    if args.skim == "stepB":
        copies.update({"skim_core.py": "skim_core.py", "needed.txt": "B1_branches_%s.txt" % year})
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
    lfn = "/".join(x for x in ("/store/user", getpass.getuser(), "tt1lWcb_Nano", "test/" + args.tag if args.tag else "",
                               year, "Data" if is_data else "MC") if x)
    for p in plans:
        folder = os.path.join(workdir, p["name"])
        os.makedirs(folder)
        pset, script = os.path.join(folder, "nano.py"), os.path.join(folder, "job.sh")
        with open(pset, "w") as f:
            # CRAB sets the input files itself. The skim only needs the year and the sample, after OVERRIDES has run.
            named = "import os as _os\n_os.environ['A1_INPUT'] = '/store/any/%s/%s/'\n" % (p["campaign"], p["primary"])
            skim = core.PRESELECT if args.skim != "none" else ""
            if skim and text.count(skim) != 1:
                sys.exit("\nunexpected cmsRun configuration, cannot prepare it for CRAB")
            f.write((text.replace(skim, named + skim) if skim else text) +
                    "\nprocess.MessageLogger.cerr.FwkReport.reportEvery = 1000\n")
        with open(script, "w") as f:
            f.write(JOB.replace("@TRIM@", "%s %s" % (year[:4], "data" if is_data else "mc") if args.variables == "slim" else "")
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
            f.write(CONFIG % dict(p, pset=pset, script=script, files=files, output=p["name"] + ".root", memory=MEMORY,
                                  limit=limit, lfn=lfn, tag=stamp, site=SITES[args.store]))


def run(samples, is_data, year, args, steps):
    """-where grid: print the plan, write the files, and submit with -submit."""
    if args.file:
        sys.exit("\n-file does not work with -where grid: CRAB takes the whole dataset. Use -lumi_mask with the lumi sections of the file")
    if args.lumi_mask and "://" not in args.lumi_mask:
        args.lumi_mask = os.path.abspath(args.lumi_mask)
        if not os.path.exists(args.lumi_mask):
            sys.exit("\n-lumi_mask: no such file: %s" % args.lumi_mask)
    plans = [plan(x, args) for x in samples]
    print(("[  A1  MiniAODv2 -> custom NanoAODv9   %s   grid  ]" % year).center(core.WIDTH, "-"))
    lines = ["%-44s %8s %7s %9s %8s" % ("", "events", "jobs", "CPU h", "GB")]
    for p in plans:
        lines.append("%-44s %8s %7d %9.0f %8.1f" % (p["name"][:44], core.events_text(p["events"]), p["jobs"], p["hours"], p["gb"]))
    if len(plans) > 1:
        lines.append("%-44s %8s %7d %9.0f %8.1f" % (("all %d samples" % len(plans), core.events_text(sum(p["events"] for p in plans))) +
                                                    tuple(sum(p[x] for p in plans) for x in ("jobs", "hours", "gb"))))
    core.table([("Setup", "%s, CRAB, %s" % (core.RELEASE, {"none": "no skim", "lepton": "early cuts before GloParT only",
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


def show_status(runs, args):
    """One line per sample. A sample is complete when all jobs finished and its files on EOS hold all its events."""
    wanted = re.split(r"[\s,]+", " ".join(args.sample or []))
    answers = ask_crab(runs, args)
    for workdir, info in runs:
        print(core.banner("CRAB   %s   %s" % (info["year"], os.path.basename(workdir))))
        lines = ["%-40s %6s %6s %6s %6s %6s %6s" % ("", "jobs", "wait", "run", "copy", "done", "failed")]
        for p in info["plans"]:
            if p.get("complete") or not p.get("task"):
                lines.append("%-40s %s" % (p["name"][:40], "complete, %d events" % p["complete"] if p.get("complete") else "not submitted"))
                continue
            project = os.path.join(p["area"], "crab_" + p["request"])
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
            if done == total:
                script = os.path.join(workdir, "count.py")
                with open(script, "w") as f:
                    f.write(COUNT.lstrip())
                # /store/user/<you>/... of CRAB is the area of this storage on EOS
                folder = os.path.join(os.path.dirname(core.area(info["store"])), p["output"].split("/", 4)[4])
                text = in_cmssw(args, ["python %s '%s' '%s'" % (script, folder, p["name"])], workdir)
                found = re.search(r"COUNTED (\d+) files, (\d+) bad, (\d+) events", text)
                files, bad, read = [int(x) for x in found.groups()] if found else (0, 0, 0)
                # a test with -events ends at a lumi section; with a lumi mask the expected number is not known
                if files == total and not bad and (read == p["whole"] or read and (p["events"] < p["whole"] or info.get("lumi_mask"))):
                    p["complete"] = read
                line += "   %s %d of %d events, %d of %d files%s" % ("complete," if p.get("complete") else "INCOMPLETE,", read, p["whole"],
                                                                     files, total, ", %d damaged" % bad if bad else "")
            elif failed:
                if args.resubmit and p["name"] in wanted:
                    text = in_cmssw(args, ["%s resubmit -d '%s' --proxy '%s'" % (CRAB, project, args.proxy)], workdir)
                    with open(os.path.join(workdir, "submit.log"), "a") as f:
                        f.write(text)
                    line += "   sent again" if "Please use ' crab status '" in text else (
                        "   RESUBMIT FAILED: %s" % " ".join(text.splitlines()[-2:]))
                else:
                    line += "   to repeat them: -status -resubmit -sample %s" % p["name"]
            lines.append(line)
        core.table([("Samples", lines)])
        info["closed"] = all(p.get("complete") for p in info["plans"])
        with open(os.path.join(workdir, "grid.json"), "w") as f:
            json.dump(info, f, indent=1)
