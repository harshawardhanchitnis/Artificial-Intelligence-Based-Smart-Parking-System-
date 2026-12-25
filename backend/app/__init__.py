"""Smart Parking backend package."""

import os

# numpy and scipy each reserve memory per OpenBLAS thread as they load, one thread per core
# by default. This has to be set before either is imported; an existing value wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
