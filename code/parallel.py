# -*- coding: utf-8 -*-
"""Single-threaded BLAS inside each worker, and the worker count.

Import this before numpy.  NW workers that each start an OpenBLAS thread pool
ask for NW x N threads and NW x the BLAS workspace, which on a 16 GB machine
exhausts memory and fails inside the allocator rather than at a check.  The
regressions here are small: the threads buy nothing and cost memory.

Two numbers matter and they are not the same.  The number of worker processes
is how the sweeps are shared out; NW below.  The BLAS thread count inside each
worker is pinned to one.  Neither changes any reported value -- every task is
seeded on its own -- but both change the wall clock, so set SBW_WORKERS if the
default does not suit the machine.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

NW = int(os.environ.get("SBW_WORKERS", "12"))
