"""Which variables the custom Nano keeps: 772 of 1989 in 2017 MC (Dec 2026). All 316 GloParT v2 scores stay.
SLIM leaves out, inside cmsRun, what steps B and C do not need; A1 appends it to the configuration.
The lists below are the HLT_ paths to keep; each job runs this file on its output (python 2 or 3):
    python A_variables.py <in.root> <out.root> <2016|2017|2018> <mc|data>"""
from __future__ import print_function
import array, shutil, sys

# read by step B (tthTreeProducer.py), all channels
READ = {
2016: """Ele27_WPTight_Gsf IsoMu24 IsoTkMu24 Ele23_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ
 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ
 Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_DZ PFHT450_SixJet40_BTagCSV_p056 PFHT400_SixJet30_DoubleBTagCSV_p056
 PFJet450 PFHT900 Mu50 TkMu50 PFMET120_PFMHT120_IDTight PFMETNoMu120_PFMHTNoMu120_IDTight MET200
 PFMET300 PFMET170_HBHECleaned""",
2017: """Ele32_WPTight_Gsf_L1DoubleEG Ele28_eta2p1_WPTight_Gsf_HT150 IsoMu27 IsoMu24_eta2p1
 Ele23_Ele12_CaloIdL_TrackIdL_IsoVL Ele23_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ
 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8
 PFHT1050 PFHT430_SixPFJet40_PFBTagCSV_1p5 PFHT380_SixPFJet32_DoublePFBTagCSV_2p2
 PFHT300PT30_QuadPFJet_75_60_45_40_TriplePFBTagCSV_3p0 Mu50 OldMu100 TkMu100
 PFMET120_PFMHT120_IDTight PFMETNoMu120_PFMHTNoMu120_IDTight PFHT500_PFMET100_PFMHT100_IDTight
 PFHT700_PFMET85_PFMHT85_IDTight PFHT800_PFMET75_PFMHT75_IDTight""",
2018: """Ele32_WPTight_Gsf Ele28_eta2p1_WPTight_Gsf_HT150 IsoMu24
 Ele23_Ele12_CaloIdL_TrackIdL_IsoVL Ele23_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL_DZ
 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ
 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass8 Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8 PFHT1050
 PFHT450_SixPFJet36_PFBTagDeepCSV_1p59 PFHT400_SixPFJet32_DoublePFBTagDeepCSV_2p94
 PFHT330PT30_QuadPFJet_75_60_45_40_TriplePFBTagDeepCSV_4p5 Mu50 OldMu100 TkMu100
 PFMET120_PFMHT120_IDTight PFMETNoMu120_PFMHTNoMu120_IDTight PFMET120_PFMHT120_IDTight_PFHT60
 PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60 PFMET200_HBHE_BeamHaloCleaned PFMETTypeOne200_HBHE_BeamHaloCleaned
 PFHT500_PFMET100_PFMHT100_IDTight PFHT700_PFMET85_PFMHT85_IDTight PFHT800_PFMET75_PFMHT75_IDTight"""}
# read by step B, but only in part of the data taking: not expected in MC
READ_DATA = {2016: "", 2017: """HT300PT30_QuadJet_75_60_45_40_TripeCSV_p07 PFHT380_SixJet32_DoubleBTagCSV_p075
 PFHT430_SixJet40_BTagCSV_p080""", 2018: """PFHT430_SixPFJet40_PFBTagCSV_1p5 PFHT430_SixPFJet40_PFBTagDeepCSV_1p5
 PFHT380_SixPFJet32_DoublePFBTagDeepCSV_2p2"""}
# the paths of the single-lepton selection, in every run that was checked (36 files, 27 Dec 2026)
SINGLE_LEPTON = {2016: "Ele27_WPTight_Gsf IsoMu24 IsoTkMu24", 2018: "Ele32_WPTight_Gsf Ele28_eta2p1_WPTight_Gsf_HT150 IsoMu24"}
# read by step B, but not in every run period of the data (2017: not in Run B)
NOT_ALWAYS = {2017: """Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8
 PFHT430_SixPFJet40_PFBTagCSV_1p5 PFHT380_SixPFJet32_DoublePFBTagCSV_2p2
 PFHT300PT30_QuadPFJet_75_60_45_40_TriplePFBTagCSV_3p0 OldMu100 TkMu100"""}
for _y in SINGLE_LEPTON:   # several others are missing in some runs, for example Mu8_Ele23 without DZ in 2016 H
    NOT_ALWAYS[_y] = " ".join(p for p in READ[_y].split() if p not in SINGLE_LEPTON[_y].split())
# for trigger-efficiency and orthogonality studies
REVIEW = {
2016: """Ele32_eta2p1_WPTight_Gsf Ele25_eta2p1_WPTight_Gsf Ele50_CaloIdVT_GsfTrkIdT_PFJet165 Ele115_CaloIdVT_GsfTrkIdT
 IsoMu27 IsoMu22_eta2p1 IsoTkMu22_eta2p1 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ
 PFMET110_PFMHT110_IDTight PFMETNoMu110_PFMHTNoMu110_IDTight PFHT650 PFHT800 PFJet500 AK8PFJet450 AK8PFJet500
 AK8PFJet360_TrimMass30 AK8PFHT700_TrimR0p1PT0p03Mass50 Photon175""",
2017: """Ele27_WPTight_Gsf Ele32_WPTight_Gsf Ele35_WPTight_Gsf Ele38_WPTight_Gsf Ele40_WPTight_Gsf
 Ele50_CaloIdVT_GsfTrkIdT_PFJet165 Ele115_CaloIdVT_GsfTrkIdT IsoMu24 IsoMu30
 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL PFMET140_PFMHT140_IDTight PFMETNoMu140_PFMHTNoMu140_IDTight
 PFMET120_PFMHT120_IDTight_PFHT60 PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60 PFMETTypeOne120_PFMHT120_IDTight
 PFMET200_HBHE_BeamHaloCleaned PFMETTypeOne200_HBHE_BeamHaloCleaned PFHT780 PFHT890 PFJet450 PFJet500
 AK8PFJet400 AK8PFJet450 AK8PFJet500 AK8PFJet550 AK8PFJet360_TrimMass30 AK8PFJet380_TrimMass30
 AK8PFJet400_TrimMass30 AK8PFJet420_TrimMass30 AK8PFHT750_TrimMass50 AK8PFHT800_TrimMass50
 AK8PFHT850_TrimMass50 AK8PFHT900_TrimMass50 AK8PFJet330_PFAK8BTagCSV_p17 Photon175 Photon200""",
2018: """Ele27_WPTight_Gsf Ele35_WPTight_Gsf Ele38_WPTight_Gsf Ele50_CaloIdVT_GsfTrkIdT_PFJet165
 Ele115_CaloIdVT_GsfTrkIdT IsoMu27 IsoMu30 Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL
 PFMET140_PFMHT140_IDTight PFMETNoMu140_PFMHTNoMu140_IDTight PFMETTypeOne140_PFMHT140_IDTight PFHT780 PFHT890
 PFJet450 PFJet500 AK8PFJet400 AK8PFJet450 AK8PFJet500 AK8PFJet550 AK8PFJet400_TrimMass30 AK8PFJet420_TrimMass30
 AK8PFHT800_TrimMass50 AK8PFHT850_TrimMass50 AK8PFHT900_TrimMass50
 AK8PFJet330_TrimMass30_PFAK8BoostedDoubleB_np4 Photon200"""}

# LHEPart_pdgId and LHEPart_status stay: step B counts the leptons with them to remove the tW overlap.
DROP = ["LHEPart_" + x for x in ("pt", "eta", "phi", "mass", "incomingpz", "spin")]


def paths(year, is_data):
    """(must be there, may be missing) as branch names"""
    def names(text):
        return ["HLT_" + p for p in text.split()]
    read, data = names(READ[year]), names(READ_DATA[year]) if is_data else []
    review = [p for p in names(REVIEW[year]) if p not in read + data]
    if not is_data:
        return read, review
    varying = names(NOT_ALWAYS[year])
    return [p for p in read if p not in varying], varying + data + review


def trim_hlt(infile, outfile, year, is_data):
    """Copy a Nano file with only the listed HLT_ flags and without DROP; every other tree and object is copied unchanged.
    A missing path that step B reads stops the job. Paths that exist only in part of the data, and the paths
    kept for studies, are written as 0 with a warning when they are missing. Files of one sample therefore always have the same branches."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    must, may = paths(year, is_data)
    fin = ROOT.TFile.Open(infile)
    if not fin or fin.IsZombie() or fin.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % infile)
    events = fin.Get("Events")
    if not events.GetEntries():   # no event passed the skim: the tree has no variables
        fin.Close()
        shutil.copy(infile, outfile)
        return
    have = set(b.GetName() for b in events.GetListOfBranches())
    lost = [p for p in must if p not in have]
    if lost:
        sys.exit("HLT paths that step B reads are missing in %s: %s" % (infile, " ".join(lost)))
    missing = [p for p in may if p not in have]
    if missing:
        print("WARNING: %d HLT paths are not in this file, written as 0: %s" % (len(missing), " ".join(missing)))
    # "HLT*" also covers HLTriggerFirstPath and HLTriggerFinalPath
    events.SetBranchStatus("HLT*", 0)
    for name in ["L1Reco_step", "L1simulation_step"] + DROP:
        if name in have:
            events.SetBranchStatus(name, 0)
    for p in must + may:
        if p in have:
            events.SetBranchStatus(p, 1)
    fout = ROOT.TFile.Open(outfile, "RECREATE", "", fin.GetCompressionSettings())
    entries, done = events.GetEntries(), set()
    for key in fin.GetListOfKeys():
        name = key.GetName()
        if name in done:
            continue
        done.add(name)
        obj = fin.Get(name)
        fout.cd()
        if obj.InheritsFrom("TTree"):
            new = obj.CloneTree(-1, "fast" if obj.GetEntries() else "")
            if name == "Events":
                for p in missing:
                    zero = array.array("B", [0])
                    b = new.Branch(p, zero, p + "/O")
                    b.SetTitle("not in the menu of this file")
                    for _ in range(entries):
                        b.Fill()
            new.Write("", ROOT.TObject.kOverwrite)
        else:
            obj.Write(name)
    fout.Close()
    fin.Close()
    check = ROOT.TFile.Open(outfile)
    tree = check.Get("Events") if check and not check.IsZombie() else None
    if not tree or tree.GetEntries() != entries or not all(tree.GetBranch(p) for p in must + may):
        sys.exit("trimmed file %s is not complete" % outfile)
    print("HLT: %d paths kept, %d events, %d branches" % (len(must + may), entries, tree.GetListOfBranches().GetEntries()))
    check.Close()


SLIM = r"""
# ---- smaller Nano: leave out what steps B and C do not need (MC and data) -----------------
# Runs in the cmsRun configuration, after the NanoTuples customisation. Python 2.
# Modules that are not in the configuration (other year, data) are skipped.
SLIM_KEEP_PARTICLE_LEVEL = True    # False: also drop particleLevel; Electron_genPartIdx/Flav then change a little

def _slim_nano(process):
    import re
    paths = list(process.paths_().values()) + list(process.endpaths_().values())
    modules = lambda: set(n for p in paths for n in p.moduleNames())
    removed = set()

    def remove(*patterns):
        for name in sorted(modules()):
            if any(re.match(p + '$', name) for p in patterns):
                for p in paths:
                    while p.remove(getattr(process, name)):
                        pass
                removed.add(name)

    def drop_columns(table, *patterns):
        table = getattr(process, table, None)
        for pset in ('variables', 'externalVariables'):
            pset = getattr(table, pset, None)
            for name in (pset.parameterNames_() if pset is not None else []):
                if any(re.match(p + '$', name) for p in patterns):
                    delattr(pset, name)

    # Level-1 flags
    remove('l1bits')
    # collections: the table, and the modules that only feed it
    remove('lowPtElectron(MC)?Table', 'lowPtElectronsMCMatchForTable(Alt)?', 'matchingLowPtElecPhoton',
           'finalLowPtElectrons', 'updatedLowPtElectrons(WithUserData)?', 'modifiedLowPtElectrons',
           'lowPtPATElectronID', 'isoForLowPtEle')
    remove('boostedTau(MC)?Table', 'boostedTausMCMatch.*ForTable', 'finalBoostedTaus', 'slimmedTausBoostedNewID',
           '(rerunDiscrimination|patTauDiscrimination).*Boosted')
    # finalTaus, finalPhotons and muonFSRphotons stay: linkedObjects, the clean masks,
    # Electron_photonIdx and Muon_fsrPhotonIdx use them.
    remove('tau(MC)?Table', 'tausMCMatch.*ForTable', 'genVisTauTable', 'genVisTaus', 'tauGenJets.*ForNano')
    remove('photon(MC)?Table', 'photonsMCMatchForTable', 'fsrTable')
    remove('isoTrackTable', 'isoForIsoTk', 'isFromLostTrackForIsoTk', 'finalIsolatedTracks', 'finalLooseMuons')
    remove('saJetTable', 'saTable', 'softActivityJets(2|5|10)?', 'chsForSATkJets')
    remove('HTXSCategoryTable', 'rivetProducerHTXS', 'genParticles2HepMCHiggsVtx')
    remove('rivet(Lepton|Photon|Met)Table', 'tautagger')
    remove('genSubJetAK8Table', 'genVertexTable', 'genVertexT0Table', 'btagWeightTable')
    remove('(calo|chs|tk)MetTable', 'deepMet.*TuneTable')
    process_out = [m for m in process.outputModules_().values()]
    for out in process_out:
        out.outputCommands.extend([
            'drop edmTriggerResults_l1bits_*_*',
            'drop nanoaodFlatTable_vertexTable_otherPVs_*',
            'drop nanoaodFlatTable_genWeightsTable_LHEReweighting_*',
            'drop nanoaodFlatTable_simpleCleanerTable_taus_*',
            'drop nanoaodFlatTable_simpleCleanerTable_photons_*'])

    # AK4 and AK8 columns
    drop_columns('jetTable', 'btagCSVV2', 'btagDeepB', 'btagDeepCvB', 'btagDeepCvL', 'btagDeepFlavQG', 'qgl',
                 '[bc]Reg(Corr|Res)')
    drop_columns('fatJetTable', 'btagCSVV2', 'btagDDBvLV2', 'btagDDCvBV2', 'btagDDCvLV2', 'btagDeepB', 'btagHbb',
                 'deepTagMD_.*', 'deepTag_.*')
    remove('bjetNN', 'cjetNN')
    # inputs that were attached to the AK4 jets only for these columns, and the pileup IDs of the other years
    jets = getattr(process, 'updatedJetsWithUserData', None)
    if jets is not None and hasattr(process, 'jetTable'):
        words = set(re.findall('[A-Za-z0-9_]+', process.jetTable.dumpPython()))
        family, still, attached = '(bJetVars|qgtagger|pileupJetId.*)$', set(), set()
        psets = [getattr(jets, n) for n in ('userFloats', 'userInts') if hasattr(jets, n)]
        for pset in psets:
            for name in pset.parameterNames_():
                attached.add(name)
                label = getattr(pset, name).getModuleLabel()
                if re.match(family, label):
                    if name in words:
                        still.add(label)
                    else:
                        delattr(pset, name)
        lost = [n for n in attached & words if not any(hasattr(p, n) for p in psets)]
        if lost:
            raise RuntimeError('slim Nano: jetTable still needs %s' % sorted(lost))
        for label in sorted(modules()):
            if re.match(family, label) and label not in still:
                remove(label)

    if not SLIM_KEEP_PARTICLE_LEVEL and hasattr(process, 'electronMCTable'):
        # match electrons to finalGenParticles only, as for muons
        import FWCore.ParameterSet.Config as cms
        process.electronMCTable.objType = cms.string('Electron')
        for name in ('mcMapDressedLep', 'mapTauAnc', 'genparticles'):
            if hasattr(process.electronMCTable, name):
                delattr(process.electronMCTable, name)
        remove('electronsMCMatchForTableAlt', 'matchingElecPhoton', 'tautaggerForMatching', 'particleLevel',
               'genParticles2HepMC', 'mergedGenParticles')

    # nothing that still runs may read a removed module
    def labels(pset):
        for name in pset.parameterNames_():
            v = getattr(pset, name)
            kind = type(v).__name__
            if kind == 'InputTag':
                yield v.getModuleLabel()
            elif kind == 'VInputTag':
                for x in v:
                    yield x.getModuleLabel() if hasattr(x, 'getModuleLabel') else str(x).split(':')[0]
            elif kind == 'PSet':
                for x in labels(v):
                    yield x
            elif kind == 'VPSet':
                for p in v:
                    for x in labels(p):
                        yield x
    for name in sorted(modules()):
        broken = set(labels(getattr(process, name))) & removed
        if broken:
            raise RuntimeError('slim Nano: %s still reads removed module(s) %s' % (name, sorted(broken)))
    print('slim Nano: %d modules removed from the path' % len(removed))
    return process

process = _slim_nano(process)
"""


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[4] not in ("mc", "data"):
        sys.exit(__doc__)
    trim_hlt(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "data")
