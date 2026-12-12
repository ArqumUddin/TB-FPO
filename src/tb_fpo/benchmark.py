"""Quantities every phase's report uses (Section 4 of the instructions)."""

import os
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
    """Peak GPU memory held by this process while the block runs, in MiB.

    Read from nvidia-smi and not from JAX, because Warp allocates outside JAX's
    allocator. JAX keeps memory it has finished with, so this includes whatever
    the process used earlier: measure a training run first, or in a new process.
    """

    def __init__(self, interval=0.5):
        self.peak = 0
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _sample(self):
        query = ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"]
        for line in subprocess.check_output(query, text=True).splitlines():
            pid, used = line.split(",")
            if int(pid) == os.getpid():
                self.peak = max(self.peak, int(used))

    def _poll(self):
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self._sample()
