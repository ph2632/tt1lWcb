"""Optional skim of A1 (-skim lepton): events without a lepton candidate and jets stop before the slow part, GloParT.
PRESELECT is appended to the cmsRun configuration. The sums over ALL events stay in the output: the Runs tree
(genWeight, scale, PDF) and the histograms allEvents, allGenWeight and allPSWeight that each job adds with this file (python 2 or 3):
    python A_skim.py <nano.root> <all_events.root>"""
from __future__ import print_function
import sys

# Close to the cuts of step B (skim_core.py: e pt > 25, mu pt > 24, |eta| < 2.4, relative isolation < 0.4), but looser.
MUON = ("pt > 23 && abs(eta) < 2.5 && isLooseMuon && (pfIsolationR04().sumChargedHadronPt + max(pfIsolationR04()"
        ".sumNeutralHadronEt + pfIsolationR04().sumPhotonEt - pfIsolationR04().sumPUPt/2, 0.0))/pt < 0.45")
# The Nano has the calibrated electron pt, which can differ much from pt in MiniAOD: with pt > 20, 15 of 902,244 signal
# events of step B were missed (60 files, 27 Dec 2026).
ELECTRON = ("pt * userFloat('ecalTrkEnergyPostCorr') / userFloat('ecalTrkEnergyPreCorr') > 24 && abs(eta) < 2.5 && "
            "(electronID('mvaEleID-Fall17-iso-V2-wpLoose') || electronID('mvaEleID-Fall17-iso-V2-wp80'))")
# at least 1 AK8 and 3 AK4 jets, before the corrections are applied again: well below the 170 and 15 of step B
AK8, N_AK8 = "pt > 150 && abs(eta) < 2.6", 1
AK4, N_AK4 = "pt > 10 && abs(eta) < 2.6", 3
# no lepton and no trigger cut for these samples: the tW overlap needs their fully hadronic part
NO_SKIM = "/ST_tW_(top|antitop)_5f_inclusiveDecays_"

# one of the 1-lepton triggers of step B, except for the samples that serve for the trigger turn-ons
TRIGGERS = {"16": "Ele27_WPTight_Gsf IsoMu24 IsoTkMu24",
            "17": "Ele32_WPTight_Gsf_L1DoubleEG Ele28_eta2p1_WPTight_Gsf_HT150 IsoMu27",
            "18": "Ele32_WPTight_Gsf Ele28_eta2p1_WPTight_Gsf_HT150 IsoMu24"}
NO_TRIGGER = "/(TTToSemiLeptonic_Vcb|TTTo2L2Nu)_"

PRESELECT = r"""
# ---- lepton candidate and jets required before GloParT; weights of all events in a second small file -----
def _preselect(process):
    import re
    sample = _os.environ.get('A1_INPUT', '')
    if re.search(%(no_skim)r, sample):
        muon = electron = 'pt > -1'
        minimum = 0
    else:
        muon, electron, minimum = %(muon)r, %(electron)r, 1
    process.a1Muons = cms.EDFilter('PATMuonSelector', src=cms.InputTag('slimmedMuons'), cut=cms.string(muon))
    process.a1Electrons = cms.EDFilter('PATElectronSelector', src=cms.InputTag('slimmedElectrons'), cut=cms.string(electron))
    process.a1Leptons = cms.EDProducer('CandViewMerger', src=cms.VInputTag('a1Muons', 'a1Electrons'))
    process.a1HasLepton = cms.EDFilter('CandViewCountFilter', src=cms.InputTag('a1Leptons'), minNumber=cms.uint32(minimum))
    process.a1Selection = cms.Sequence()
    if minimum and not re.search(%(no_trigger)r, sample):   # first, because it costs nothing
        year = re.search('Summer20UL(1[678])|/Run20(1[678])', sample)
        if not year:
            raise RuntimeError('no year in the name of the input file: %%s' %% sample)
        process.a1Trigger = cms.EDFilter('HLTHighLevel', TriggerResultsTag=cms.InputTag('TriggerResults', '', 'HLT'),
            HLTPaths=cms.vstring(['HLT_%%s_v*' %% x for x in %(triggers)r[year.group(1) or year.group(2)].split()]),
            eventSetupPathsKey=cms.string(''), andOr=cms.bool(True), throw=cms.bool(False))
        process.a1Selection += process.a1Trigger
    process.a1Selection += (process.a1Muons + process.a1Electrons + process.a1Leptons + process.a1HasLepton)
    # the jets come last: they are read only for events with a lepton
    for name, source, cut, number in (('AK8', 'slimmedJetsAK8', %(ak8)r, %(n_ak8)d), ('AK4', 'slimmedJets', %(ak4)r, %(n_ak4)d)):
        setattr(process, 'a1' + name, cms.EDFilter('PATJetSelector', src=cms.InputTag(source), cut=cms.string(cut),
                                                   cutLoose=cms.string(''), nLoose=cms.uint32(0)))
        setattr(process, 'a1Has' + name, cms.EDFilter('CandViewCountFilter', src=cms.InputTag('a1' + name),
                                                      minNumber=cms.uint32(number)))
        process.a1Selection += getattr(process, 'a1' + name) + getattr(process, 'a1Has' + name)
    process.nanoAOD_step.insert(0, process.a1Selection)
    outputs = list(process.outputModules_().values())
    assert len(outputs) == 1, 'one Nano output module expected'
    outputs[0].SelectEvents = cms.untracked.PSet(SelectEvents=cms.vstring('nanoAOD_step'))
    # all events: the modules that count the generator weights, and the pileup
    tables = [getattr(process, x) for x in ('genWeightsTable', 'puTable') if hasattr(process, x)]
    tables = [x for x in tables if x.label() in process.nanoAOD_step.moduleNames()]
    process.a1AllEvents = cms.OutputModule('NanoAODOutputModule',
        fileName=cms.untracked.string('file:all_events.root'),
        dataset=cms.untracked.PSet(dataTier=cms.untracked.string('NANOAODSIM'), filterName=cms.untracked.string('')),   # for CRAB
        outputCommands=cms.untracked.vstring('drop *', 'keep nanoaodFlatTable_genWeightsTable__*',
            'keep nanoaodFlatTable_genWeightsTable_PS_*', 'keep nanoaodFlatTable_puTable_*_*'))
    process.a1AllEvents_step = cms.EndPath(process.a1AllEvents)
    steps = [process.a1AllEvents_step]
    if tables:
        process.a1Weights_step = cms.Path(sum(tables[1:], tables[0]))
        steps.insert(0, process.a1Weights_step)
    if process.schedule is not None:
        process.schedule.insert(0, steps[0])
        if len(steps) > 1:
            process.schedule.append(steps[1])
    return process

process = _preselect(process)
""" % {"no_skim": NO_SKIM, "muon": MUON, "electron": ELECTRON, "triggers": TRIGGERS, "no_trigger": NO_TRIGGER, "ak8": AK8, "n_ak8": N_AK8, "ak4": AK4, "n_ak4": N_AK4}


def add_sums(nano, all_events):
    """Add the sums over all events that the Runs tree does not have to the Nano file, as histograms."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    fin = ROOT.TFile.Open(all_events)
    if not fin or fin.IsZombie() or fin.TestBit(ROOT.TFile.kRecovered):
        sys.exit("bad file %s" % all_events)
    tree = fin.Get("Events")
    entries, names = tree.GetEntries(), set(b.GetName() for b in tree.GetListOfBranches())
    fout = ROOT.TFile.Open(nano, "UPDATE")
    hists = [ROOT.TH1D("allEvents", "events read", 1, 0, 1)]
    hists[0].SetBinContent(1, entries)
    if "genWeight" in names:   # not in data; bin i of allPSWeight = sum of genWeight * PSWeight[i], as step B reads it
        hists.append(ROOT.TH1D("allGenWeight", "sum of genWeight", 1, 0, 1))
        tree.Draw("0.5>>allGenWeight", "genWeight", "goff")
        hists.append(ROOT.TH1D("allPSWeight", "sum of genWeight * PSWeight[i]", 4, 0, 4))
        tree.Draw("Iteration$>>allPSWeight", "genWeight*PSWeight", "goff")
    if "Pileup_nTrueInt" in names:
        hists.append(ROOT.TH1D("allPileup_nTrueInt", "genWeight against Pileup_nTrueInt", 1000, 0, 100))
        tree.Draw("Pileup_nTrueInt>>allPileup_nTrueInt", "genWeight", "goff")
    fout.cd()
    for h in hists:
        h.Write("", ROOT.TObject.kOverwrite)
    kept = fout.Get("Events").GetEntries()
    print("skim: %d of %d events kept, %.2f%%" % (kept, entries, 100.0 * kept / max(1, entries)))
    fout.Close()
    fin.Close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    add_sums(sys.argv[1], sys.argv[2])
