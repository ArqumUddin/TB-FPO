"""Quantities every phase's report uses (Section 4 of the instructions)."""

import subprocess
import threading


def convergence_index(returns, tolerance=0.02):
    """Index of the first evaluation from which return stays near its final value."""
    if not len(returns):
        raise ValueError("no evaluations")
    final = returns[-1]
    band = tolerance * abs(final)
    index = len(returns) - 1
    # Walk back from the end, so a run that reaches the band, drops out and
    # recovers is dated from the recovery.
    while index > 0 and abs(returns[index - 1] - final) <= band:
        index -= 1
    return index


class GpuMemory:
    """Peak memory in use on the GPU while the block runs, in MiB.

    Read from nvidia-smi and not from JAX, because Warp allocates outside JAX's
    allocator. It counts the whole card, so `baseline` is kept for the desktop.
    """

    def __init__(self, interval=0.5):
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    @staticmethod
    def _used():
        query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.check_output(query, text=True).split()[0])

    def _poll(self):
        while not self._stop.wait(self._interval):
            self.peak = max(self.peak, self._used())

    def __enter__(self):
        self.baseline = self.peak = self._used()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._used())
