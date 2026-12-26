#!/usr/bin/env python3
"""A1, Run 2 2017: MiniAODv2 -> custom NanoAODv9 with GloParT v2 scores.

Test on lxplus (default: 1000 signal events):
    python3 A1_NanoTuples_Run2_2017.py
Full signal on HTCondor (writes the job files; add --submit to really submit):
    python3 A1_NanoTuples_Run2_2017.py --where batch -n -1 --events-per-job 15000 --tag V1
CRAB configuration only:
    python3 A1_NanoTuples_Run2_2017.py --where grid
All options: --help. The code shared by all years is in A_core.py.
"""
from A_core import main

if __name__ == "__main__":
    main("2017")
