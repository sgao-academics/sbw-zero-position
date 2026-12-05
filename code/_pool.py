# -*- coding: utf-8 -*-
"""Single-threaded BLAS for pool workers.

Import this before numpy.  24 workers that each start an OpenBLAS thread pool
ask for 24 x N threads and 24 x the BLAS workspace, which exhausted 10 GB of
free RAM and produced "Memory allocation still failed after 10 retries".  The
regressions in this paper are small; the threads buy nothing and cost memory.

Two numbers matter and they are not the same: the number of worker processes
is how the sweeps are shared out, and it stays at NW.  The BLAS thread count
inside each worker is pinned to one here.
"""
# ---------------------------------------------------------------------------
# Replication package note: paths are resolved from this file, so the archive
# runs wherever it is unpacked.  The working tree this was developed in used
# absolute Windows paths; those are the only lines that differ.
# ---------------------------------------------------------------------------
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_DATA = _os.path.join(_ROOT, "results")
_FIGS = _os.path.join(_ROOT, "figures")
_CODE = _os.path.dirname(_os.path.abspath(__file__))

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

NW = 12
