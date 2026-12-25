"""UniAD v2.0 as the perception of HUGSIM.

`observation.py` turns a HUGSIM observation into UniAD's test input, `model.py` builds UniAD from an unchanged
checkout, `history.py` gives it the 0.5 s time step it was trained with, and `perception.py` turns its outputs
into cplan's `PerceptionFrame`.

`observation.py` and `heads.py` adapt code from UniAD (https://github.com/OpenDriveLab/UniAD) and its HUGSIM
port UniAD_SIM (https://github.com/hyzhou404/UniAD_SIM), both under the Apache License 2.0, see
LICENSE-APACHE-2.0 in this folder. The changes are named in the two files.
"""
