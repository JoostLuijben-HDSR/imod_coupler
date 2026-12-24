# Trial: the unsaturated zone of MetaSWAP in Python

An independent rebuild of the calculation rules of MetaSWAP V9, in Python and numpy. It reads the same input files and has the same
functions for the coupling with MODFLOW 6, so it runs on Linux without a Windows dll.

**This is not a product of Deltares and it has not been reviewed.** Do not use it for real studies.

It is based on the public theory report of MetaSWAP V9, the input manual and the output of `MetaSWAP.dll`. The dll was not decompiled.

Use in iMOD Coupler: `dll = "metaswap_python/metaswap.py"` under `[driver.kernels.metaswap]`. The other settings do not change.
If paths in the input do not exist on this computer, add `paden.txt` to the MetaSWAP folder with lines like `Z:\data = /data`.

Not included: Penman-Monteith, WOFOST, salt, bypass flow, crop rotation, drip irrigation, the surface water model and the output files of
MetaSWAP itself. The program stops with a message if the input asks for one of the first six. Comments in the code are in Dutch.
