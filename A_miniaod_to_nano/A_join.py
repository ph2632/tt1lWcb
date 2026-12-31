"""Last part of step 01: join the many small Nano files of a complete sample into files of about -size GB.

-join submits one small batch job per joined file; the jobs run A_join_files.py, which compares each file with its inputs.
The next -status counts the events of the joined files. Only if all events of DAS are there, it exchanges the files: the small
ones leave the folder, the joined ones <sample>_joined_<k>_of_<n>.root enter it, the sample gets a line in
A1_joined_<year>.txt, so that it is not made again, and the small files are deleted. The folder never holds both kinds."""
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import A_core as core

SETUP = """source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=%s
cd /cvmfs/cms.cern.ch/%s/cms/cmssw/%s/src
eval "$(scramv1 runtime -sh)"
"""

WORKER = r"""#!/bin/bash
# usage: join.sh <joined file> <list of files> <A_join_files.py>
if [ "$IN_EL7" != "1" ]; then
    export IN_EL7=1
    exec @CONTAINER@ --command-to-run /bin/bash "$0" "$@"
fi
set -e
LIST=$(readlink -f "$2"); CODE=$(readlink -f "$3")
WORK=$(mktemp -d "${TMPDIR:-/tmp}/A1_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
@SETUP@
cd "$WORK"
python "$CODE" join "$1" "$LIST"
"""

SUBMIT = """universe = vanilla
executable = join.sh
arguments = $(target) $BASENAME(list) A_join_files.py
transfer_input_files = %(code)s, $(list)
transfer_output_files = ""
should_transfer_files = YES
MY.SendCredential = True
request_memory = 2500
request_disk = %(disk)d
+MaxRuntime = 43200
max_retries = 2
priority = 10
output = log/$(ClusterId).$(ProcId).out
error = log/$(ClusterId).$(ProcId).err
log = log/$(ClusterId).log
queue target, list from jobs.txt
"""


def environment(year):
    """The lines that set up the release of this period, without our own code"""
    soft = core.software(year)
    return SETUP % (soft.arch, soft.arch, soft.release)


def book(args, year):
    return os.path.join(os.path.dirname(args.workdir), "A1_joined_%s.txt" % year)


def joined(args, year):
    """Names of the samples that are joined: they are complete and are not made again."""
    if args.tag or not os.path.exists(book(args, year)):
        return set()
    with open(book(args, year)) as f:
        return {line.split()[0] for line in f if line.strip() and not line.startswith("#")}


def closed(year):
    """{sample: events} of the MC samples ended without their last jobs, by -status -close (CRAB) or -join -close (batch): fewer than in DAS"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "A1_closed_%s.txt" % year)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {line.split()[0]: int(line.split()[1]) for line in f if line.strip() and not line.startswith("#")}


def close_batch(x, have, year):
    """-join -close: the line of A1_closed_<year>.txt for an MC sample from batch whose missing files cannot be made. The sums of
    weights are those of the files, so the normalisation follows by itself."""
    path, others = os.path.join(os.path.dirname(os.path.abspath(__file__)), "A1_closed_%s.txt" % year), []
    if os.path.exists(path):   # one line per sample
        with open(path) as f:
            others = [line for line in f if line.split()[:1] != [x["name"]]]
    with open(path, "w") as f:
        f.writelines(others)
        f.write("%s %d %d %d %d %s\n" % (x["name"], sum(y["events"] for y in have), x["das_events"],
                                         len(have), len(x["every"]), time.strftime("%Y-%m-%d_%H:%M")))


def parts_made(args, year):
    """{sample: events} of the tests of a part of a sample on CRAB (their runs are not in A1_closed_<year>.txt)"""
    made = {}
    for path in sorted(glob.glob(os.path.join(args.workdir, "%s_grid_*" % year, "grid.json"))):
        with open(path) as f:
            made.update({p["name"]: p["complete"] for p in json.load(f)["plans"] if p.get("complete") and "/test/%s/" % args.tag in p["output"] + "/"})
    return made


def small_files(sample):
    """The files of A1 of one sample: from batch in the folder itself, from CRAB in folders below it"""
    batch = [x for x in glob.glob("%s/%s_*.root" % (sample["outdir"], sample["name"]))
             if re.match(re.escape(sample["name"]) + r"_[0-9A-Fa-f]{8}(-[0-9A-Fa-f-]+)?\.root$", os.path.basename(x))]
    crab = [x for x in glob.glob("%s/%s/*/*/*/%s_*.root" % (sample["outdir"], sample["primary"], sample["name"]))
            if re.match(re.escape(sample["name"]) + r"_\d+\.root$", os.path.basename(x))]
    return sorted(batch), sorted(crab)


def samples_made(args, year):
    """Dataset names of the listed samples that have small files, for -join without -sample"""
    outdir = os.path.join(args.outbase, "test/" + args.tag if args.tag else "", year, "Data" if args.data else "MC")
    names = []
    for name, several in core.known_names(args.samples).items():
        batch, crab = small_files({"name": name, "outdir": outdir, "primary": several[0].strip("/").split("/")[0]})
        if batch or crab:
            names.append(several[0])
    if not names:
        sys.exit("\nNo small Nano files in %s: nothing to join" % outdir)
    return names


def joined_folder(outdir, args, year):
    """Where the joined files go: beside the small ones, but for 2024 (JOINED_IN) in the other EOS area, which has more space"""
    other = core.run3.JOINED_IN.get(year)
    return outdir.replace(args.outbase, core.area(other, year)) if other and args.outbase == core.area("cms", year) else outdir


def groups(files, size):
    """The files in groups of one to two times this many GB, close to one time for a large sample"""
    sizes = [os.path.getsize(x) / 1e9 for x in files]
    n = max(1, int(sum(sizes) / size))
    result, total = [[] for _ in range(n)], 0
    for x, gb in zip(files, sizes):
        result[min(n - 1, int(n * total / max(sum(sizes), 1e-9)))].append(x)
        total += gb
    return [x for x in result if x]


def open_runs(args):
    """[(folder, information)] of the runs that join files and are not finished"""
    runs = []
    for path in sorted(glob.glob(os.path.join(args.workdir, "*_join_*", "join.json"))):
        with open(path) as f:
            runs.append((os.path.dirname(path), json.load(f)))
    return runs


def states_of(x, folder, info):
    """The states of the jobs of one sample of a run"""
    jobs = core.job_states(os.path.join(folder, "log", info["cluster"] + ".log"), sum(len(y["parts"]) for y in info["samples"]))
    return [jobs[n] for n in x["jobs"]]


def run(samples, year, args):
    """Submit the jobs for these samples, or only show the plan without -submit."""
    import A_grid
    busy, again = set(), []
    for folder, info in open_runs(args):
        for x in info["samples"] if info["year"] == year else ():
            states = {y["state"] for y in states_of(x, folder, info)}
            if x.get("done"):
                continue
            if states <= {"DONE", "FAILED", "REMOVED"} and states != {"DONE"}:   # ended without all its files: may be joined again
                again.append((folder, x["name"]))
            else:
                busy.add(x["name"])
    in_queue = core.in_queue(args)
    on_grid = {p["name"] for _, info in A_grid.open_runs(args) if info["year"] == year for p in info["plans"] if p.get("task") and not p.get("complete")}
    plan, rows = [], []
    for x in samples:
        batch, crab = small_files(x)
        files, whole, why = batch or crab, sum(f["events"] for f in x["every"]), ""
        if crab and x["part"] < 1 and args.tag:   # the last lumi section is taken whole: the number is that of -status
            whole = parts_made(args, year).get(x["name"], whole)
        elif (crab or batch) and not args.tag:
            whole = closed(year).get(x["name"], whole)
        have = []   # -close: the MiniAOD files whose Nano file is there
        if args.close and batch and not crab and len(batch) < len(x["every"]):
            there = set(map(os.path.basename, batch))
            have = [y for y in x["every"] if "%s_%s.root" % (x["name"], x["ids"][y["name"]]) in there]
            read, every = sum(y["events"] for y in have), sum(y["events"] for y in x["every"])
            if args.data or args.tag or len(have) != len(batch) or read < (1 - A_grid.CLOSE_LOSS) * every:
                have = []
            else:
                whole = read
        if x["name"] in joined(args, year):
            why = "joined already"
        elif x["name"] in busy:
            why = "being joined now"
        elif x["name"] in on_grid or any(re.match(re.escape("%s/%s_" % (x["outdir"], x["name"])) + "[0-9A-F]{8}[_.]", f) for f in in_queue):
            why = "still being made"
        elif batch and crab:
            why = "LEFT OUT: files of batch and of CRAB"
        elif not files or batch and len(batch) != len(x["every"]) and not have:
            why = "not complete: %d of %d files" % (len(files), len(x["every"]))
        elif not all(map(os.path.getsize, files)):   # what a failed copy leaves
            why = "not complete: %d of %d files are empty" % (sum(not os.path.getsize(f) for f in files), len(files))
        if why:
            rows.append("%-44s %s" % (x["name"], why))
            continue
        if (have or batch and x["part"] < 1 and not args.tag) and args.submit:
            close_batch(x, have or x["every"], year)
        parts = groups(files, args.size)
        rows.append("%-44s %5d files, %6.2f GB  ->  %d%s" % (x["name"], len(files), sum(map(os.path.getsize, files)) / 1e9, len(parts),
                    "   without %d files, %.2f%% of the events" % (len(x["every"]) - len(have), 100 - 100.0 * read / every) if have else ""))
        plan.append({"name": x["name"], "dataset": x["dataset"], "outdir": x["outdir"], "joined": joined_folder(x["outdir"], args, year), "whole": whole, "parts": parts,
                     "targets": ["%s_joined_%d_of_%d.root" % (x["name"], n, len(parts)) for n in range(1, len(parts) + 1)]})
    core.table([("Samples", rows)])
    if not plan:
        return
    jobs = sum(len(x["parts"]) for x in plan)
    if not args.submit:
        core.table([("Jobs", "%d on batch; nothing is submitted without  -submit" % jobs)])
        return
    folder = os.path.join(args.workdir, "%s_join_%s" % (year, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(os.path.join(folder, "log"))
    lines, biggest = [], 0
    for x in plan:
        x["tmp"] = os.path.join(args.outbase, "test/" + args.tag if args.tag else "", year, "tmp", "join", x["name"])
        x["made"] = joined_folder(x["tmp"], args, year)   # the same area as the joined files, for the exchange
        for path in (x["tmp"], x["made"], x["joined"]):
            os.makedirs(path, exist_ok=True)
        x["jobs"] = list(range(len(lines), len(lines) + len(x["parts"])))
        for target, part in zip(x["targets"], x["parts"]):
            name = os.path.join(folder, target[:-len(".root")] + ".txt")
            with open(name, "w") as f:
                f.write("\n".join(core.on_eos(y) for y in part) + "\n")
            lines.append("%s %s" % (core.on_eos(os.path.join(x["made"], target)), name))
            biggest = max(biggest, sum(map(os.path.getsize, part)))
    with open(os.path.join(folder, "jobs.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, "join.sh"), "w") as f:
        worker = WORKER.replace("python ", "python3 ") if core.is_run3(year) else WORKER
        f.write(worker.replace("@CONTAINER@", core.software(year).container).replace("@SETUP@", environment(year).strip()))
    os.chmod(os.path.join(folder, "join.sh"), 0o755)
    code = os.path.join(os.path.dirname(os.path.abspath(__file__)), "A_join_files.py")
    shutil.copy(code, folder)
    with open(os.path.join(folder, "join.sub"), "w") as f:
        f.write(SUBMIT % {"code": os.path.join(folder, "A_join_files.py"), "disk": int(4 * biggest / 1e3) + 2000000})
    p = subprocess.run(["condor_submit", "join.sub"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    found = re.search(r"submitted to cluster (\d+)", p.stdout)
    if not found:
        shutil.rmtree(folder)
        sys.exit("\ncondor_submit failed:\n" + p.stdout)
    with open(os.path.join(folder, "join.json"), "w") as f:
        json.dump({"year": year, "tag": args.tag, "cluster": found.group(1), "samples": plan}, f, indent=1)
    for old, name in again:   # the earlier run gives up the samples that are joined again now
        if name in {x["name"] for x in plan}:
            with open(os.path.join(old, "join.json")) as f:
                info = json.load(f)
            info["samples"] = [dict(x, done=True) if x["name"] == name else x for x in info["samples"]]
            with open(os.path.join(old, "join.json"), "w") as f:
                json.dump(info, f, indent=1)
    core.table([("Submitted", "%d jobs, cluster %s. When they have ended, -status checks and exchanges the files" % (jobs, found.group(1)))])


def count(files, folder, year):
    """(files, events kept, events read) from the files themselves"""
    script, names = os.path.join(folder, "count.sh"), os.path.join(folder, "count.txt")
    with open(names, "w") as f:
        f.write("\n".join(core.on_eos(x) for x in files) + "\n")
    with open(script, "w") as f:
        f.write("#!/bin/bash\n%s%s '%s' count '%s'\n" % (environment(year), "python3" if core.is_run3(year) else "python", os.path.join(folder, "A_join_files.py"), names))
    p = subprocess.run([core.software(year).container, "--command-to-run", "/bin/bash", script], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    found = re.search(r"COUNTED (\d+) files, (\d+) events kept, (\d+) events read", p.stdout)
    return tuple(int(x) for x in found.groups()) if found else None


def exchange(x, info, folder, args):
    """Check the joined files of one sample and put them in the place of the small ones. If this is stopped at any point,
    the next call goes on from there. Returns what was done, or what is wrong."""
    new = [os.path.join(x.get("joined", x["outdir"]), t) for t in x["targets"]]
    made = [os.path.join(x.get("made", x["tmp"]), t) for t in x["targets"]]
    found = count([b if os.path.exists(b) else a for a, b in zip(new, made)], folder, info["year"])
    if not found or found[0] != len(new) or found[2] != x["whole"]:
        return "%s: NOT exchanged, joined files have %s of %d events" % (x["name"], found[2] if found else "unknown", x["whole"])
    away = os.path.join(x["tmp"], "small")
    os.makedirs(away, exist_ok=True)
    small = [f for part in x["parts"] for f in part]
    for f in small:
        if os.path.exists(f):
            os.rename(f, os.path.join(away, os.path.basename(f)))
    for a, b in zip(made, new):
        if os.path.exists(a):
            os.rename(a, b)
    if any(os.path.exists(f) for f in small) or not all(os.path.exists(b) for b in new):
        return "%s: exchange not finished, the next -status goes on" % x["name"]
    if not info["tag"] and x["name"] not in joined(args, info["year"]):
        path = book(args, info["year"])
        head = "" if os.path.exists(path) else "# Complete samples whose Nano files are joined: name, joined files, small files before, events kept, events read, dataset\n"
        with open(path, "a") as f:
            f.write(head + "%-44s %4d %6d %11d %12d  %s\n" % (x["name"], len(new), len(small), found[1], found[2], x["dataset"]))
    for f in small:
        gone = os.path.join(away, os.path.basename(f))
        if os.path.exists(gone):
            os.remove(gone)
    for path in sorted({os.path.dirname(f) for f in small} - {x["outdir"]}):   # empty folders of CRAB
        while len(path) > len(x["outdir"]) and os.path.isdir(path) and not os.listdir(path):
            os.rmdir(path)
            path = os.path.dirname(path)
    if x.get("made", x["tmp"]) != x["tmp"]:
        shutil.rmtree(x["made"])
    shutil.rmtree(x["tmp"])
    return "%s: %d files joined into %d, all %d events there" % (x["name"], len(small), len(new), found[2])


def status(args):
    """Lines for -status, after exchanging the files of the samples whose jobs have ended well"""
    lines = []
    for folder, info in open_runs(args):
        lock = os.path.join(folder, "lock")
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 3600:   # left by a -status that was stopped
            os.rmdir(lock)
        try:
            os.mkdir(lock)
        except OSError:
            lines.append("another -status is working on %s" % os.path.basename(folder))
            continue
        try:
            for x in info["samples"]:
                if x.get("done"):
                    continue
                jobs = states_of(x, folder, info)
                states = collections.Counter(y["state"] for y in jobs)
                if set(states) == {"DONE"}:
                    lines.append(exchange(x, info, folder, args))
                    x["done"] = not os.path.exists(x["tmp"])
                    with open(os.path.join(folder, "join.json"), "w") as f:
                        json.dump(info, f, indent=1)
                else:
                    lines.append("%s: %s" % (x["name"], ", ".join("%d %s" % (k, s.lower()) for s, k in states.items())))
                    bad = [n for n, y in zip(x["jobs"], jobs) if y["state"] in ("FAILED", "REMOVED", "HELD")]
                    if bad:
                        lines[-1] += ", see %s" % core.near(os.path.join(folder, "log", "%s.%d.err" % (info["cluster"], bad[0])))
        finally:
            os.rmdir(lock)
        if all(x.get("done") for x in info["samples"]):
            shutil.rmtree(folder)
    return lines
