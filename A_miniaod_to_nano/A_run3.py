"""Everything of step 01 that is special for Run 3 (periods after 2018): MiniAODv6 -> NanoAODv15. Used by A_core.py.

The Nano is the central NanoAODv15 of CMSSW_15_0_2. GloParT v3 is in MiniAODv6 already, so nothing slow runs again: its 256
hidden features are stored as FatJet_gpt3node_<i>. Step 02 makes the 374 raw scores from them, with raw_scores() and the last layers of
the official model (LAYER, next to this file). FatJet_gpt3_Xbc = score 4 + score 5. AK8 jets without a result (pT < 150 GeV before the
corrections) have 0 in all features and -1 in Xbc.

The worker runs this file in the CMSSW environment, in the place of A_variables.py of Run 2 (python 3):
    python3 A_run3.py <nano.root> <output.root> <year> <mc or data> <slim or all> <LAYER>
"""
import os
import re
import sys

RELEASE = "CMSSW_15_0_2"
ARCH = "el9_amd64_gcc12"
CONTAINER = "/cvmfs/cms.cern.ch/common/cmssw-el9"
AREA = "CMSSW_15_0_X_run3"     # the folder of the built release in cmssw_areas
LAYER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glopart_v03_lastlayer.npz")

# Conditions and era of the central NanoAODv15 (TOP-RunIII2024Summer24NanoAODv15-00001)
YEARS = {"2024": dict(campaign="RunIII2024Summer24MiniAODv6", era="Run3_2024",
                      mc="150X_mcRun3_2024_realistic_v2", data="150X_dataRun3_v2")}
ALLOW_FULL_2024 = True   # True after Antonis has approved the storage for the full 2024 samples
JOINED_IN = {"2024": "cern"}   # -join writes to /eos/user: the CMS area, where CRAB writes, has too little space for the Nano of Run 2 and 2024
TEST_EVENTS = 100000      # largest -events while ALLOW_FULL_2024 is False
GRID_CHECKED = True       # CRAB against the batch script, 29 Dec 2026: 4380 events, 510 kept, all variables the same, scores within 6e-5
NOT_PREPARED = ["2022", "2022EE", "2023", "2023BPix", "2025"]
SCORES = "GloParT v3: its 256 nodes, which give all 374 scores"
# as NANO in A_core.py, from 1000 to 5000 events of the 2024 signal on 28 Dec 2026: kB per event, kB per file, number of variables
NANO = {("slim", "all"): (4.4, 2300, 1138), ("all", "all"): (4.2, 2300, 2382)}

# ---- early cuts: those of A_skim.py for 2017. Differences: PUPPI instead of CHS jets, the Run 3 electron IDs next to the
# loose one of 2017, and the plain electron pt (MiniAODv6 has no scale and smearing corrections)
MUON = ("pt > 23 && abs(eta) < 2.5 && isLooseMuon && (pfIsolationR04().sumChargedHadronPt + max(pfIsolationR04()"
        ".sumNeutralHadronEt + pfIsolationR04().sumPhotonEt - pfIsolationR04().sumPUPt/2, 0.0))/pt < 0.45")
ELECTRON = ("pt > 24 && abs(eta) < 2.5 && (electronID('mvaEleID-Fall17-iso-V2-wpLoose') || "
            "electronID('mvaEleID-RunIIIWinter22-iso-V1-wp90') || electronID('mvaEleID-RunIIIWinter22-iso-V1-wp80'))")
AK8, N_AK8 = "pt > 150 && abs(eta) < 2.6", 1
AK4, N_AK4 = "pt > 10 && abs(eta) < 2.6", 3
TRIGGERS = ["HLT_IsoMu24", "HLT_Ele30_WPTight_Gsf"]
NO_TRIGGER = "/(TTtoLNuCB|TTto2L2Nu)[_-]"      # signal and dileptonic tt (also bbDPS), as for 2017: no trigger cut
# ---- variables: Level-1, taus, photons and the HLT paths that are not listed are dropped, the rest stays
DROP = r"^(L1_|L1simulation_step|L1Reco_step|HLTrigger(First|Final)Path|n?Tau(_|$)|n?boostedTau(_|$)|n?Photon(_|$)|n?TauProd(_|$)|n?GenVisTau(_|$)|LHEPart_(pt|eta|phi|mass|incomingpz|spin)$)"
KEEP_HLT = """IsoMu24 IsoMu24_eta2p1 IsoMu27 Mu50 HighPtTkMu100 CascadeMu100 Ele30_WPTight_Gsf Ele32_WPTight_Gsf
 Ele32_WPTight_Gsf_L1DoubleEG Ele35_WPTight_Gsf Ele38_WPTight_Gsf Ele40_WPTight_Gsf Ele28_eta2p1_WPTight_Gsf_HT150
 Ele30_eta2p1_WPTight_Gsf_CentralPFJet35_EleCleaned Ele50_CaloIdVT_GsfTrkIdT_PFJet165 Ele115_CaloIdVT_GsfTrkIdT Ele135_CaloIdVT_GsfTrkIdT
 Ele50_CaloIdVT_GsfTrkIdT_AK8PFJet230_SoftDropMass40 Ele50_CaloIdVT_GsfTrkIdT_AK8PFJet230_SoftDropMass40_PNetBB0p06
 IsoMu50_AK8PFJet230_SoftDropMass40 IsoMu50_AK8PFJet230_SoftDropMass40_PNetBB0p06
 Ele23_Ele12_CaloIdL_TrackIdL_IsoVL Ele23_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ
 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass8
 PFHT330PT30_QuadPFJet_75_60_45_40_TriplePFBTagDeepJet_4p5 PFHT330PT30_QuadPFJet_75_60_45_40_PNet3BTag_4p3 PFHT400_SixPFJet32_PNet2BTagMean0p50 PFHT450_SixPFJet36_PNetBTag0p35
 PFHT280_QuadPFJet30_PNet2BTagMean0p55 PFHT780 PFHT890 PFHT1050
 PFMET120_PFMHT120_IDTight PFMETNoMu120_PFMHTNoMu120_IDTight PFMET120_PFMHT120_IDTight_PFHT60 PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60
 PFMET140_PFMHT140_IDTight PFMETNoMu140_PFMHTNoMu140_IDTight PFMETTypeOne140_PFMHT140_IDTight PFMET200_BeamHaloCleaned
 PFHT500_PFMET100_PFMHT100_IDTight PFHT700_PFMET85_PFMHT85_IDTight PFHT800_PFMET75_PFMHT75_IDTight
 PFJet450 PFJet500 AK8PFJet400 AK8PFJet450 AK8PFJet500 AK8PFJet550 AK8PFJet400_SoftDropMass30 AK8PFJet425_SoftDropMass30
 AK8PFJet230_SoftDropMass40_PNetBB0p06 AK8PFJet250_SoftDropMass40_PNetBB0p06 Photon175 Photon200""".split()
# ---- -where batch and grid, and the cuts of step B (A_run3_skim.py)
SKIM = "A_run3_skim.py"        # written as skim_core.py in the jobs
MEMORY_GRID = 3000             # MB; cmsRun peaked at 2.5 GB
# percentage of the events in the final file, by the start of the sample name: measured with 1000 to 10000 events (29 Dec 2026: signal,
# tt, ttW, ttZ, ttH, DY and W above 100 GeV, data of 2024G), else from the bins beside it or the similar samples of 2017
KEPT = {name: float(x) / 100 for name, x in (line.split() for line in """
DYto2L-2Jets_Bin-MLL-50-PTLL-100 9.9;DYto2L-2Jets_Bin-MLL-50-PTLL-200 36.6;DYto2L-2Jets_Bin-MLL-50-PTLL-400 48.9
DYto2L-2Jets_Bin-MLL-50-PTLL-600 49;TTH-HtoNon2B 16.6;WtoLNu-2Jets_Bin-1J-PTLNu-40 0.1
WtoLNu-2Jets_Bin-1J-PTLNu-100 0.5;WtoLNu-2Jets_Bin-1J-PTLNu-200 5;WtoLNu-2Jets_Bin-1J-PTLNu-400 15
WtoLNu-2Jets_Bin-1J-PTLNu-600 25;WtoLNu-2Jets_Bin-2J-PTLNu-40 0.8;WtoLNu-2Jets_Bin-2J-PTLNu-100 5.4
WtoLNu-2Jets_Bin-2J-PTLNu-200 25.8;WtoLNu-2Jets_Bin-2J-PTLNu-400 35;WtoLNu-2Jets_Bin-2J-PTLNu-600 40
TTBB-TTtoLNu2Q 13;TTBB-TTto2L2Nu 16.7;TTBB-TTto4Q 0.04
TTtoLNuCB 11.5;TTtoLNu2Q 9.5;TTto2L2Nu 12.8;TTto4Q 0.04;TBbarto2Q 0.02;TbarBto2Q 0.02;TBbartoL 2.9;TbarBtoL 2.9
TbarBQtoLNu 1.1;TBbarQtoLNu 1.1;TbarBQto2Q 0.02;TBbarQto2Q 0.02;TbarWplustoLNu2Q 8.3;TWminustoLNu2Q 8.3;TbarWplusto2L2Nu 8.3
TWminusto2L2Nu 8.3;TbarWplusto4Q 0.04;TWminusto4Q 0.04;TTLNu 25.4;TTW-WtoQQ 12.6;TTLL 38;TTNuNu 10;TTZ-ZtoQQ 12.1;TTH 16.4
WtoLNu-2Jets 5;DYto2L-2Jets 5;DYto2L-4Jets 0.1;Wto2Q 0.03;Zto2Q 0.04;QCD-4Jets 0.04;WWtoLNu2Q 3.0;WZto2L2Q 4.7
Muon0 0.25;Muon1 0.25;EGamma0 0.26;EGamma1 0.26""".strip().replace(";", "\n").splitlines())}
SKIMMED = 3.8                  # kB per event in the final file, with the nodes and without the raw scores (4.4 with the scores instead)
NHID, NRAW, BITS = 256, 374, 12                # hidden features, raw scores, bits of the mantissa that are kept
STORE_SCORES = False           # True: also store the raw scores. They follow from the stored features, with raw_scores() and LAYER, to
                               # better than 7e-5 (12 bits, two files of the signal, 2 Jan 2027), so they only cost space: 1.7 against 1.2 kB per event

DRIVER = """cmsDriver.py --scenario pp --era %s --customise Configuration/DataProcessing/Utils.addMonitoring --step NANO \\
  --conditions %s --datatier %s --eventcontent %s --%s -n -1 --no_exec \\
  --python_filename "%s" --fileout file:nano.root --filein file:input.root
"""

HIDDEN = """
# ---- hidden features of GloParT v3 for the raw scores, dropped again by A_run3.py ----
from PhysicsTools.NanoAOD.common_cff import Var
for _i in range(%d):
    setattr(process.fatJetTable.variables, 'gpt3hid_%%03d' %% _i,
            Var("bDiscriminator('pfGlobalParticleTransformerAK8JetTags:hidNeuron%%03d')" %% _i, float, doc='GloParT v3 hidden feature', precision=-1))
""" % NHID

PRESELECT = r"""
# ---- skim before the Nano step, as in 2017; weights and pileup of all events in a second small file ----
def _preselect(process):
    import re
    sample = _os.environ.get('A1_INPUT', '')
    if '/store/' not in sample:
        raise RuntimeError('no sample in the name of the input file: %%s' %% sample)
    process.a1Muons = cms.EDFilter('PATMuonSelector', src=cms.InputTag('slimmedMuons'), cut=cms.string(%(muon)r))
    process.a1Electrons = cms.EDFilter('PATElectronSelector', src=cms.InputTag('slimmedElectrons'), cut=cms.string(%(electron)r))
    process.a1Leptons = cms.EDProducer('CandViewMerger', src=cms.VInputTag('a1Muons', 'a1Electrons'))
    process.a1HasLepton = cms.EDFilter('CandViewCountFilter', src=cms.InputTag('a1Leptons'), minNumber=cms.uint32(1))
    process.a1Selection = cms.Sequence()
    if not re.search(%(no_trigger)r, sample):   # first, because it costs nothing
        process.a1Trigger = cms.EDFilter('HLTHighLevel', TriggerResultsTag=cms.InputTag('TriggerResults', '', 'HLT'),
            HLTPaths=cms.vstring([x + '_v*' for x in %(triggers)r]), eventSetupPathsKey=cms.string(''), andOr=cms.bool(True), throw=cms.bool(True))
        process.a1Selection += process.a1Trigger
    # the selectors must not stop the path: only the counters do
    process.a1Selection += cms.ignore(process.a1Muons) + cms.ignore(process.a1Electrons) + process.a1Leptons + process.a1HasLepton
    for name, source, cut, number in (('AK8', 'slimmedJetsAK8', %(ak8)r, %(n_ak8)d), ('AK4', 'slimmedJetsPuppi', %(ak4)r, %(n_ak4)d)):
        setattr(process, 'a1' + name, cms.EDFilter('PATJetSelector', src=cms.InputTag(source), cut=cms.string(cut),
                                                   cutLoose=cms.string(''), nLoose=cms.uint32(0)))
        setattr(process, 'a1Has' + name, cms.EDFilter('CandViewCountFilter', src=cms.InputTag('a1' + name), minNumber=cms.uint32(number)))
        process.a1Selection += cms.ignore(getattr(process, 'a1' + name)) + getattr(process, 'a1Has' + name)
    process.nanoAOD_step.insert(0, process.a1Selection)
    outputs = list(process.outputModules_().values())
    assert len(outputs) == 1, 'one Nano output module expected'
    outputs[0].SelectEvents = cms.untracked.PSet(SelectEvents=cms.vstring('nanoAOD_step'))
    process.a1AllEvents = cms.OutputModule('NanoAODOutputModule', fileName=cms.untracked.string('file:all_events.root'),
        dataset=cms.untracked.PSet(dataTier=cms.untracked.string('NANOAODSIM'), filterName=cms.untracked.string('')),
        outputCommands=cms.untracked.vstring('drop *', 'keep nanoaodFlatTable_genWeightsTable__*',
            'keep nanoaodFlatTable_genWeightsTable_PS_*', 'keep nanoaodFlatTable_puTable_*_*'))
    process.a1AllEvents_step = cms.EndPath(process.a1AllEvents)
    steps = [process.a1AllEvents_step]
    if outputs[0].dataset.dataTier.value() == 'NANOAODSIM':   # not in data
        process.a1Weights_step = cms.Path(process.genWeightsTable + process.puTable)
        steps.insert(0, process.a1Weights_step)
    process.schedule.insert(0, steps[0])
    if len(steps) > 1:
        process.schedule.append(steps[1])
    return process

process = _preselect(process)
""" % {"muon": MUON, "electron": ELECTRON, "triggers": TRIGGERS, "no_trigger": NO_TRIGGER, "ak8": AK8, "n_ak8": N_AK8, "ak4": AK4, "n_ak4": N_AK4}


def driver(year, is_data, cfg):
    """The cmsDriver.py command of the central NanoAODv15"""
    y, kind, tier = YEARS[year], "data" if is_data else "mc", "NANOAOD" if is_data else "NANOAODSIM"
    return DRIVER % (y["era"], y[kind], tier, tier, kind, cfg)


def check(args):
    """Stop, before anything is written, if something that Run 3 needs is missing or not ready."""
    if args.part_scores != "all":
        sys.exit("\n-part_scores selected is only for Run 2: Run 3 always stores the 256 nodes of GloParT v3")
    if args.store == "ihep":
        sys.exit("\n-store ihep is not tested for Run 3")
    if not os.path.exists(LAYER):
        sys.exit("\nMissing: %s, the last layer of GloParT v3" % LAYER)
    if not os.path.isdir(os.path.join(args.cmssw, "src")):
        sys.exit("\nNo release in %s, or EOS does not show it on this node now. Try another lxplus node." % args.cmssw)


def not_ready(year, args):
    """Text if this cannot be done for a period of Run 3 yet, else None"""
    if year in NOT_PREPARED:
        return "%s is not prepared yet; of Run 3 only 2024 is" % year
    if args.where == "grid" and not GRID_CHECKED:
        return "-where grid is blocked for Run 3 until the files of the CRAB test are checked (GRID_CHECKED in A_run3.py); -where batch works"
    if (args.submit or args.where == "local") and not args.join and not ALLOW_FULL_2024 and not (args.events and args.events <= TEST_EVENTS):
        return ("full samples of Run 3 are not allowed before Antonis has approved their storage (ALLOW_FULL_2024 in A_run3.py). "
                "For a test use -tag NAME and -events N, at most %d" % TEST_EVENTS)


# ---- in the job, after cmsRun -------------------------------------------------------------------------------------
def round_mantissa(x, bits):
    """float32 with the mantissa rounded to `bits` bits, so that it compresses well"""
    import numpy as np
    shift = 23 - bits
    i = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((i + np.uint32(1 << (shift - 1))) & np.uint32((0xffffffff << shift) & 0xffffffff)).view(np.float32)


def raw_scores(hidden, layer):
    """Softmax scores; -1 for jets without a tagger result (MiniAOD: uncorrected pT < 150 GeV), whose hidden features are all 0"""
    import numpy as np
    w0, b0, w1, b1 = [layer["main.part.fc." + k] for k in ("0.0.weight", "0.0.bias", "1.weight", "1.bias")]
    z = (np.maximum(hidden @ w0.T + b0, 0) @ w1.T + b1)[:, :NRAW]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    z = z / z.sum(axis=1, keepdims=True)
    z[~hidden.any(axis=1)] = -1
    return z.astype(np.float32)


def finish(infile, outfile, slim, layer):
    """Copy a Nano file with the hidden features in 12 bits, X->bc and, with STORE_SCORES, the raw scores; with slim, without DROP and the HLT paths that are
    not in KEEP_HLT. A path that is not in the menu of this file is written as 0, so that all files of a sample have the same branches."""
    import array
    import shutil
    import awkward as ak
    import numpy as np
    import ROOT
    import uproot
    ROOT.gROOT.SetBatch(True)
    fin = ROOT.TFile.Open(infile)
    if not fin or fin.IsZombie() or fin.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % infile)
    events = fin.Get("Events")
    n = events.GetEntries()
    if not n:   # no event passed the skim: the tree has no variables
        fin.Close()
        shutil.copy(infile, outfile)
        return
    tree = uproot.open(infile)["Events"]
    names, counts = set(tree.keys()), tree["nFatJet"].array(library="np").astype(int)
    first = np.concatenate([[0], np.cumsum(counts)])

    def flat(name):
        return ak.to_numpy(ak.flatten(tree[name].array()))

    hidden = np.stack([flat("FatJet_gpt3hid_%03d" % i) for i in range(NHID)], axis=1)
    raw = raw_scores(hidden, np.load(layer)) if len(hidden) else np.zeros((0, NRAW), np.float32)
    if (hidden < -999).any():   # CMSSW writes -1000 if the tagger is neither in the MiniAOD nor computed in the job
        sys.exit("GloParT v3 has no result at all in %s" % infile)
    # a missing result comes from the pT cut in MiniAOD and shows as 0 in the central scores; anything else is an error
    empty, central = ~hidden.any(axis=1), flat("FatJet_globalParT3_QCD") == 0
    pt = flat("FatJet_pt").astype(float) * (1 - flat("FatJet_rawFactor"))
    if (empty != central).any() or (empty & (pt > 150.5)).any():
        sys.exit("GloParT v3: the hidden features do not fit to the central scores in %s" % infile)
    nodes = round_mantissa(hidden, BITS)   # what is stored; the scores must follow from it
    if len(nodes) and np.abs(raw_scores(nodes, np.load(layer)) - raw).max() > 1e-3:
        sys.exit("GloParT v3: the scores do not follow from the stored hidden features in %s" % infile)
    xbc = np.where(empty, -1, round_mantissa(raw[:, 4] + raw[:, 5], BITS)).astype(np.float32)
    raw = round_mantissa(raw, BITS)

    missing = []
    if slim:
        listed = ["HLT_" + p for p in KEEP_HLT]
        lost = [p for p in TRIGGERS if p not in names]
        if lost:
            sys.exit("HLT paths of the skim are missing in %s: %s" % (infile, " ".join(lost)))
        missing = [p for p in listed if p not in names]
        if missing:
            print("WARNING: %d HLT paths are not in this file, written as 0: %s" % (len(missing), " ".join(missing)))
        for b in names:
            if re.search(DROP, b) or (b.startswith("HLT_") and b not in listed):
                events.SetBranchStatus(b, 0)
    events.SetBranchStatus("FatJet_gpt3hid_*", 0)
    fout = ROOT.TFile.Open(outfile, "RECREATE", "", fin.GetCompressionSettings())
    new = events.CloneTree(0)
    node_buffers = [array.array("f", [0.] * max(1, int(counts.max()))) for _ in range(nodes.shape[1])]
    for i, b in enumerate(node_buffers):
        new.Branch("FatJet_gpt3node_%d" % i, b, "FatJet_gpt3node_%d[nFatJet]/F" % i).SetTitle("GloParT-3 hidden feature %d (input of the last layers)" % i)
    stored = ([(i, raw[:, i]) for i in range(NRAW)] if STORE_SCORES else []) + [(NRAW, xbc)]
    buffers = [array.array("f", [0.] * max(1, int(counts.max()))) for _ in stored]
    for (i, _), b in zip(stored, buffers):
        name = "FatJet_gpt3_%d" % i if i < NRAW else "FatJet_gpt3_Xbc"
        new.Branch(name, b, "%s[nFatJet]/F" % name).SetTitle(
            "GloParT-3 raw score %d (from the hidden features)" % i if i < NRAW else "GloParT-3 X->bc = raw score 4 + 5")
    zero = array.array("B", [0])
    for p in missing:
        new.Branch(p, zero, p + "/O").SetTitle("not in the menu of this file")
    views = [np.frombuffer(b, dtype=np.float32) for b in buffers]
    node_views = [np.frombuffer(b, dtype=np.float32) for b in node_buffers]
    for e in range(n):
        events.GetEntry(e)
        i, j = first[e], first[e + 1]
        for k, view in enumerate(node_views):
            view[:j - i] = nodes[i:j, k]
        for view, (_, values) in zip(views, stored):
            view[:j - i] = values[i:j]
        new.Fill()
    new.Write("", ROOT.TObject.kOverwrite)
    done = {"Events"}
    for key in fin.GetListOfKeys():
        name = key.GetName()
        if name in done:
            continue
        done.add(name)
        obj = fin.Get(name)
        fout.cd()
        if obj.InheritsFrom("TTree"):
            obj.CloneTree(-1, "fast" if obj.GetEntries() else "").Write("", ROOT.TObject.kOverwrite)
        else:
            obj.Write(name)
    fout.Close()
    fin.Close()
    f = ROOT.TFile.Open(outfile)
    tree = f.Get("Events") if f and not f.IsZombie() else None
    if not tree or tree.GetEntries() != n or not tree.GetBranch("FatJet_gpt3_Xbc"):
        sys.exit("the file %s is not complete" % outfile)
    print("GloParT v3: %d AK8 jets, %d without a result (-1); %d events, %d branches" % (
        len(hidden), empty.sum(), n, tree.GetListOfBranches().GetEntries()))
    f.Close()


if __name__ == "__main__":
    if len(sys.argv) != 7 or sys.argv[4] not in ("mc", "data") or sys.argv[5] not in ("slim", "all"):
        sys.exit(__doc__)
    for library in ("OMP", "OPENBLAS"):   # one core, also for numpy
        os.environ[library + "_NUM_THREADS"] = "1"
    finish(sys.argv[1], sys.argv[2], sys.argv[5] == "slim", sys.argv[6])
