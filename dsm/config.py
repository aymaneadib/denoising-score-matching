"""Run settings shared by the whole study: session setup, seeds, floating-point precision and experiment sizes.

Every random draw of the experiments goes through an explicit torch.Generator (`gen`), seeded either by a fixed integer
or by `seed_of(...)`, a deterministic hash of the setting. Re-running any part of the notebook gives the same numbers.
"""

import os
import warnings
import zlib

import numpy as np
import torch


# ---- Session --------------------------------------------------------------------------------------------------------

def setup(seed=0, max_threads=8):
    """Prepare the session: number of CPU threads, global seeds, float32 as default dtype, no UserWarnings.
    Returns the number of threads torch will use."""
    warnings.filterwarnings("ignore", category=UserWarning)
    torch.set_num_threads(min(max_threads, os.cpu_count() or 4))
    torch.manual_seed(seed)
    np.random.seed(seed)
    set_precision(32)
    return torch.get_num_threads()


def set_precision(bits):
    """Default float dtype: the small-model check of Sec. 3.1 uses float64, the samplers float32 for speed."""
    torch.set_default_dtype(torch.float64 if bits == 64 else torch.float32)


# ---- Experiment sizes -----------------------------------------------------------------------------------------------

# Number of chains of each experiment. Large runs are split in chunks so that memory stays low.
RUN_SIZES = dict(
    n_33=10_000,            # chains of the sampler check of Sec. 3.3
    n_p1=16_000,            # B1: chains per run of plain Langevin ...
    chunk_p1=4_000,         # ... in chunks of this size
    n_sweep=200_000,        # B2: chains per sampler and level in d = 1 ...
    chunk=100_000,          # ... in chunks of this size
    n_red=20_000,           # reduction test in d = 2, 10: chains per run ...
    chunk_red=10_000,       # ... in chunks of this size
)


# ---- Random number generators ---------------------------------------------------------------------------------------

def gen(seed):
    """CPU torch.Generator seeded with `seed` (all random draws of the experiments use explicit generators)."""
    return torch.Generator().manual_seed(int(seed))


def seed_of(*key):
    """Deterministic seed of a setting: the same key always gives the same seed, different settings different seeds.
    Example: seed_of("B2", (12, 0.9), 2) is the seed shared by the four runs of that setting and level."""
    return zlib.crc32(repr(key).encode()) % (2 ** 31 - 1000)
