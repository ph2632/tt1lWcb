#!/usr/bin/env python3
"""01: read MiniAODv2, compute the GloParT v2 scores, write custom NanoAODv9.

-year is 2016APV, 2016noAPV, 2017 or 2018, or 2024 of Run 3: there it reads MiniAODv6 and writes NanoAODv15 with the scores of
GloParT v3 (PRODUCTION/A_run3.py); for the moment only here on lxplus, not with -where batch or grid. The samples to produce are the lines without # in
A1_samples_<year>.txt.

    python3 01_MiniAOD_to_Nano.py -year 2018 -sample TTToSemiLeptonic_Vcb -events 1000
                                                                  test of one sample on lxplus
    python3 01_MiniAOD_to_Nano.py -year 2024 -sample TTtoLNuCB -events 1000 -skim lepton     Run 3, with the early cuts
    python3 01_MiniAOD_to_Nano.py -year 2018 -where batch          next block of samples, HTCondor files only
    python3 01_MiniAOD_to_Nano.py -year 2018 -where batch -submit  the same, and submit
    python3 01_MiniAOD_to_Nano.py -status                          state of the open batch runs, all years

-sample takes one or several samples, with their short or full names: -sample TTWJetsToQQ,ZZ

Without -events, all events of each sample are used. A batch run makes only the Nano files that
do not exist yet, up to -block GB, so the same command makes the next ones. For data, give the full
DAS name with -sample. All options: -h
The code is in PRODUCTION/A_core.py; the sample lists, job folders and links to the Nano files are in PRODUCTION/ too.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "PRODUCTION"))
from A_core import main

if __name__ == "__main__":
    main(doc=__doc__)
