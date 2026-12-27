#!/usr/bin/env python3
"""A1, 2017: read MiniAODv2, compute the GloParT v2 scores, write custom NanoAODv9.

The samples to produce are the lines without # in A1_samples_2017.txt.

    python3 A1_MiniAOD_to_Nano_2017.py -events 1000          test on lxplus
    python3 A1_MiniAOD_to_Nano_2017.py -where batch          all events, HTCondor files only
    python3 A1_MiniAOD_to_Nano_2017.py -where batch -submit  the same, and submit
    python3 A1_MiniAOD_to_Nano_2017.py -status               live state of the last batch run
    python3 A1_MiniAOD_to_Nano_2017.py -where grid           CRAB configuration only

Without -events, all events of each sample are used. A batch run makes only the Nano files that
do not exist yet, so after a failure the same command makes the missing ones. All options: -h
The code shared by all years is in A_core.py.
"""
from A_core import main

if __name__ == "__main__":
    main("2017", __doc__)
