"""Background NVML sampler.

Two quantities are sampled:
- utilization.gpu: % of time any kernel was running.
- utilization.memory: % of time device memory was being read or written.

Both are coarse. They show trends (busy on memory vs busy on math), not a roofline. For that,
compare the measured step time against policy.forward_cost.
Needs `pip install nvidia-ml-py`; without it summary() is empty.
"""
import threading
import time


class GpuSampler:
    def __init__(self, interval=0.05, index=0):
        self.interval, self.samples, self._nv, self._thread = interval, [], None, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            u = self._nv.nvmlDeviceGetUtilizationRates(self._h)
            self.samples.append((time.perf_counter(), u.gpu, u.memory))
            time.sleep(self.interval)

    def __enter__(self):
        self.samples = []
        if self._nv is not None:
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def summary(self):
        if not self.samples:
            return {}
        n = len(self.samples)
        return {"gpu_util": sum(s[1] for s in self.samples) / n, "mem_util": sum(s[2] for s in self.samples) / n,
                "n_samples": n}
