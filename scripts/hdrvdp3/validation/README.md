# HDR-VDP-3 quality validation reproduction

This portable runner is derived from the historical FINAL04 workflow. It is not the original pinned/resumable runner and has not yet been end-to-end tested. The 513-case manifest selects the three evaluated scenes and all nine encodings. The historical results are described in the final validation report; this runner does not certify those results anew.

Requirements: Windows PowerShell, built IQM and runtime directory, FFmpeg on PATH, Python with NumPy, Octave 11.3.0 with image and statistics packages, clean official HDR-VDP-3 v3.0.7, and compatible gaussian_columns.mex in a separate directory. The exporter checks the official hdrvdp3.m hash and MEX resolution. Obtain/build the compatible Gaussian MEX separately; its build procedure is not established by this package. Dataset directory must contain the original LIVE HDR MP4 filenames. No dataset or third-party binary is bundled.

Example (replace paths):

    .\run_validation.ps1 -Dataset C:\data\LIVEHDR -Official C:\ref\hdrvdp-3.0.7 -Mex C:\ref\mex -Exe C:\IQM\build-hdrvdp3\bin\IQM.exe -Runtime C:\IQM\build-hdrvdp3\runtime -Octave C:\Octave\mingw64\bin\octave-cli.exe -Python C:\Python311\python.exe -Output C:\results\smoke -MaxCases 1

Default: one case. Set MaxCases to 0 for all 513. Output must be new. All maps and decoded frames are retained; a full run requires substantial disk space. No automatic deletion or resume. The known C_map exception is not waived; exit 2 indicates one or more failed cases. Comparator tolerances are unchanged. This runner does not enforce the historical dependency hash inventory.