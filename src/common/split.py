"""
Split of the sources into test, validation and training (system model, section 9),
the same for MUSIC and channel charting. Test: 20% of the sources (seed 0).
Validation: 10% of all the sources, drawn from the non test ones (seed 7).
Training: the remaining ones. The split is by source, so all the measurements
of a source fall in the same group. Same indices as the old repository.
"""
import numpy as np

from src.common.config import SPLIT_SEED, TEST_FRAC, VAL_SEED, VAL_FRAC


def split_sources(n_sources):
    """Sorted source indices: test, val, train and trainval (= train + val)."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_sources)
    n_test = int(round(TEST_FRAC * n_sources))
    test, trainval = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    v = np.random.default_rng(VAL_SEED).permutation(trainval)
    n_val = int(round(VAL_FRAC * n_sources))
    return dict(test=test, val=np.sort(v[:n_val]), train=np.sort(v[n_val:]), trainval=trainval)