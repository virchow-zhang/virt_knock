"""Local streams matching the default R >= 3.6 RNG kinds for this pipeline.

Reference: R RNG.c (MT initialization, R_unif_index), snorm.c (Inversion).
No calls to R, external random inputs or changes to process-wide RNG state.
"""
import numpy as np
from scipy.special import ndtri


class RStream:
    def __init__(self, seed):
        if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_))
                or not -2147483647 <= int(seed) <= 2147483647):
            raise ValueError("R seed must be an integer from -2147483647 to 2147483647")
        word = int(seed)
        state = np.empty(624, dtype=np.uint32)
        # R first scrambles 50 words, then replaces the position slot
        # (word 51) by 624. The following 624 words are the MT state.
        for i in range(51 + len(state)):
            word = (69069 * word + 1) & 0xffffffff
            if i >= 51:
                state[i-51] = word
        self._mt = np.random.RandomState(0)
        self._mt.set_state(('MT19937', state, 624, 0, 0.))

    def uniform(self, count):
        raw = self._mt.randint(0, 2**32, size=count, dtype=np.uint32)
        u = raw.astype(np.float64) * (2.**-32)
        u[raw == 0] = .5 / (2**32 - 1)
        return u

    def normal_matrix(self, rows, cols):
        pairs = self.uniform(2 * rows * cols).reshape(-1, 2)
        # R's Inversion path constructs a high-resolution probability
        # from two uniforms. R matrices are filled column by column.
        p = (np.floor(pairs[:, 0] * 2**27) + pairs[:, 1]) / 2**27
        return ndtri(p).reshape((rows, cols), order='F')

    def indices(self, n, count):
        if not 1 <= n <= 2147483647:
            raise ValueError("R sampling requires a positive 32-bit population size")
        bits = (int(n) - 1).bit_length()
        words = 1 + bits // 16
        result = np.empty(count, dtype=np.int64)
        pos = 0
        while pos < count:
            # Never overdraw: the next network continues this stream.
            pieces = self._mt.randint(0, 2**32, size=(count-pos, words), dtype=np.uint32)
            candidates = pieces[:, 0] >> 16
            if words == 2:
                candidates = (candidates << 16) | (pieces[:, 1] >> 16)
            candidates &= (1 << bits) - 1
            accepted = candidates[candidates < n]
            result[pos:pos+len(accepted)] = accepted
            pos += len(accepted)
        return result

    def choice(self, n, size, replace=True):
        if replace:
            return self.indices(n, size)
        if not 0 <= size <= n:
            raise ValueError("Cannot sample more elements than the population without replacement")
        pool = np.arange(n)
        result = np.empty(size, dtype=np.int64)
        for i in range(size):
            j = self.indices(n-i, 1)[0]
            result[i] = pool[j]
            pool[j] = pool[n-1-i]
        return result


def make_stream(seed, mode):
    if mode not in ('r', 'numpy'):
        raise ValueError("rng_mode must be 'r' or 'numpy'")
    if mode == 'r' and seed is not None and not isinstance(seed, np.random.Generator):
        return RStream(seed)
    return np.random.default_rng(seed)
