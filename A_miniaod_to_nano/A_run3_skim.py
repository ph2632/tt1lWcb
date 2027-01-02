"""Skim one Nano file of Run 3 (2024) for step B: as skim_core.py for Run 2, whose place it takes in the jobs (python 3, PyROOT).

    python3 A_run3_skim.py merged.root skim.root B1_branches_2024.txt <dataset name> 2024

Differences: the names of NanoAODv15, its electron IDs, the jet ID from the energy fractions (NanoAODv15 stores none), PUPPI jets.
The scores of GloParT v3 have fewer bits already (A_run3.py), and the Runs tree has the parton-shower sums already.
Any problem raises RuntimeError; then do not use the output.
"""
import os
import re
import sys

# At least 1 loose lepton, pT below the final cuts of step B. Electrons that fail WP80: for fake-lepton studies, as WPL in Run 2
LEPTON = ("(Sum$(Electron_pt>25 && abs(Electron_eta)<2.4 && (Electron_mvaIso_WP80 || ((Electron_mvaIso_WP90 || Electron_mvaNoIso_WP90 || "
          "Electron_cutBased>=1) && Electron_pfRelIso03_all<0.4)))"
          " + Sum$(Muon_pt>24 && abs(Muon_eta)<2.4 && Muon_looseId && Muon_pfRelIso04_all<0.4)) >= 1")
# AK4PUPPI_TightLeptonVeto of the JME file jetid.json.gz of 2024, for |eta| < 2.6
JET_ID = ("Jet_chHEF>=0.01 && Jet_neHEF<0.99 && Jet_chEmEF<0.8 && Jet_neEmEF<0.9 && Jet_muEF<0.8 && Jet_chMultiplicity>=1 && "
          "Jet_chMultiplicity+Jet_neMultiplicity>=2")
JETS = "Sum$(Jet_pt>15 && abs(Jet_eta)<2.4 && %s) >= 3 && Sum$(FatJet_pt>170 && abs(FatJet_eta)<2.4) >= 1" % JET_ID
# The 1-lepton triggers; in data only the one of the dataset. The samples of NO_TRIGGER keep all events, as in 2017
TRIGGERS = {"2024": {"Muon": ["HLT_IsoMu24"], "EGamma": ["HLT_Ele30_WPTight_Gsf"]}}
NO_TRIGGER = r"(TTtoLNuCB|TTto2L2Nu)[_-]"
SCORES, NODES = 375, 256    # FatJet_gpt3_0 to 373 and FatJet_gpt3_Xbc; FatJet_gpt3node_0 to 255 if A_run3.py stores them
# Variables that are kept in addition to those of the list, if they exist
EXTRA = r"""FatJet_gpt3_.* FatJet_gpt3node_.* FatJet_globalParT3_.* FatJet_particleNet_.* FatJet_(tau4|n2b1|n3b1|lsf3|genJetAK8Idx|hadronFlavour)
 n?SubJet(_(area|eta|mass|phi|pt|rawFactor|hadronFlavour|btagDeepFlavB|btagUParTAK4B|UParTAK4RegPtRawCorr))? n?GenJetAK8(_.*)? n?SubGenJetAK8(_.*)?
 Jet_btag(PNet|UParTAK4|DeepFlav).* Jet_(PNet|UParTAK4)Reg.* Jet_(puIdDisc|partonFlavour|muonIdx[12]|nConstituents|svIdx[12]) GenJet_(mass|partonFlavour)
 PuppiMET_.* PFMET_.* RawPFMET_.* RawPuppiMET_.* GenMET_.* LHE_.* n?LHEPdfWeight n?LHEScaleWeight n?PSWeight n?LHEPart(_pdgId)?
 Pileup_.* PV_npvs(Good)? Rho_fixedGridRhoFastjetAll Flag_.* HLT_.* GenPart_status
 Electron_(mva(No)?Iso(_WP.*)?|cutBased|charge|dxy|dz|sip3d|pfRelIso03_all|r9|seedGain|superclusterEta|convVeto|lostHits|genPart(Idx|Flav))
 Muon_((loose|medium)Id|pfRelIso0[34]_all|pfIsoId|dxy|dz|sip3d|ptErr|bsConstrained.*|genPartFlav)""".split()


def skim(input, output, settings):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    if sorted(settings) != ["dataset", "needed", "year"] or not settings["dataset"] or settings["year"] not in TRIGGERS:
        raise RuntimeError("settings: needed, dataset and year (one of %s), not %s" % (sorted(TRIGGERS), settings))
    dataset, triggers = settings["dataset"], TRIGGERS[settings["year"]]
    with open(settings["needed"]) as f:
        needed = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    source = ROOT.TFile.Open(input)
    if not source or source.IsZombie():
        raise RuntimeError("cannot open " + input)
    events, runs = source.Get("Events"), source.Get("Runs")
    n, names = events.GetEntries(), [b.GetName() for b in events.GetListOfBranches()]
    mc = "genWeight" in names
    if mc:
        paths = [] if re.match(NO_TRIGGER, dataset) else sorted(sum(triggers.values(), []))
    else:
        stream = re.sub(r"\d+$", "", dataset)
        if stream not in triggers:
            raise RuntimeError("the trigger cut in data needs the dataset Muon0, Muon1, EGamma0 or EGamma1, not " + dataset)
        paths = triggers[stream]
    keep = [b for b in names if b in needed or re.match("(%s)$" % "|".join(EXTRA), b)]
    found, nodes = [sum(b.startswith(x) for b in keep) for x in ("FatJet_gpt3_", "FatJet_gpt3node_")]
    if (found, nodes) not in ((SCORES, 0), (SCORES, NODES), (1, NODES)):
        raise RuntimeError("%d GloParT v3 scores in the file, not %d, and %d nodes" % (found, SCORES, nodes))
    if mc:
        missing, lhe = needed - set(names), {b for b in needed if re.match("n?LHE", b)}
        missing -= lhe if lhe <= missing else set()                  # WW, WZ and ZZ have no LHE information
        if missing:
            raise RuntimeError("variables that step B needs are missing: %s" % sorted(missing))
    cut = " && ".join([LEPTON, JETS] + (["(%s)" % " || ".join(paths)] if paths else []))
    lost = [b for b in re.findall(r"\b(?:Electron|Muon|Jet|FatJet|HLT)_\w+", cut) if b not in keep]
    if lost:
        raise RuntimeError("the cut needs %s" % lost)

    # Sums over ALL events, before any cut: the Runs tree against the histograms that A_skim.py filled
    h_events, h_weight, h_ps = [source.Get(x) for x in ("allEvents", "allGenWeight", "allPSWeight")]
    generated, rows, sumw, sums = n, [], None, None
    if mc:
        rows = [(int(r.genEventCount), float(r.genEventSumw)) for r in runs]
        sumw = sum(r[1] for r in rows)
        if not h_events or not h_weight:
            raise RuntimeError("the histograms of all events are not in the file")
        generated = int(round(h_events.GetBinContent(1)))
        if sum(r[0] for r in rows) != generated or generated < n:
            raise RuntimeError("%d events before any cut, but the Runs tree says %d" % (generated, sum(r[0] for r in rows)))
        if abs(h_weight.GetBinContent(1) / sumw - 1) > 1e-5:
            raise RuntimeError("the sum of genWeight, %r, is not the one of the Runs tree, %r" % (h_weight.GetBinContent(1), sumw))
        if h_ps and runs.GetBranch("PSSumw"):
            sums = [h_ps.GetBinContent(i + 1) / sumw for i in range(h_ps.GetNbinsX())]
            stored = [0.] * len(sums)
            for r in runs:
                values = list(r.PSSumw)
                if len(values) != len(sums) and r.genEventCount:
                    raise RuntimeError("PSSumw of the Runs tree has %d values, not %d" % (len(values), len(sums)))
                stored = [a + r.genEventSumw * b / sumw for a, b in zip(stored, values)]
            if any(abs(a - b) > 1e-4 * max(1, abs(b)) for a, b in zip(stored, sums)):
                raise RuntimeError("PSSumw of the Runs tree, %s, is not the sum over all events, %s" % (stored, sums))

    wanted = events.GetEntries(cut)
    events.SetBranchStatus("*", 0)
    for b in keep:
        events.SetBranchStatus(b, 1)
    final = ROOT.TFile(output, "recreate", "", 209)                  # LZMA, level 9
    small = events.CopyTree(cut)
    small.Write("", ROOT.TObject.kOverwrite)
    for key in sorted({k.GetName() for k in source.GetListOfKeys()} - {"Events", "ParameterSets"}):
        x = source.Get(key)
        final.cd()
        if x.InheritsFrom("TTree"):
            x.CloneTree(-1).Write("", ROOT.TObject.kOverwrite)
        else:
            x.Write(key)
    final.Close()
    source.Close()

    # Checks of the finished file
    f = ROOT.TFile.Open(output)
    t = f.Get("Events")
    kept, there = t.GetEntries(), {b.GetName() for b in t.GetListOfBranches()}
    if kept != wanted or there != set(keep):
        raise RuntimeError("%d events and %d variables in the skim, expected %d and %d" % (kept, len(there), wanted, len(keep)))
    if mc and [(int(r.genEventCount), float(r.genEventSumw)) for r in f.Get("Runs")] != rows:
        raise RuntimeError("the sums of weights changed in the skim")
    if any(t.GetEntry(i) <= 0 for i in range(kept)):
        raise RuntimeError("cannot read all events of the skim")
    f.Close()
    return {"read": n, "kept": kept, "generated": generated, "sum_of_weights": sumw, "PS_sums": sums, "branches": len(there),
            "year": settings["year"], "bytes": os.path.getsize(output), "cut": cut}


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    print(skim(sys.argv[1], sys.argv[2], dict(zip(("needed", "dataset", "year"), sys.argv[3:]))))
