#!/usr/bin/env python3
"""A1, 2017: read MiniAODv2, compute the GloParT v2 scores, write custom NanoAODv9.

    python3 A1_MiniAOD_to_Nano_2017.py -events 1000          test on lxplus (signal)
    python3 A1_MiniAOD_to_Nano_2017.py -where batch          all events, HTCondor files only
    python3 A1_MiniAOD_to_Nano_2017.py -where batch -submit  the same, and submit
    python3 A1_MiniAOD_to_Nano_2017.py -status               state of the last submitted batch run
    python3 A1_MiniAOD_to_Nano_2017.py -where grid           CRAB configuration only

Without -events, all events of the sample are used. All options: -h
The code shared by all years is in A_core.py.
"""
from A_core import main

if __name__ == "__main__":
    main("2017", __doc__)
