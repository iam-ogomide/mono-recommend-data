"""CPU-time sampling for an explicitly selected dedicated inference process."""
from __future__ import annotations

import psutil


class ProcessCpuMeter:
    def __init__(self, pid: int):
        self._process = psutil.Process(pid)
        if self._process.name().lower().removesuffix(".exe") != "llama-server":
            raise ValueError("ORCHESTRATOR_LLAMA_PID must identify llama-server")
        self._created = self._process.create_time()
        self.read()

    def read(self) -> float:
        try:
            if not self._process.is_running() or self._process.create_time() != self._created:
                raise RuntimeError("The monitored llama-server process is no longer running")
            times = self._process.cpu_times()
            return times.user + times.system
        except psutil.Error:
            raise RuntimeError("Cannot read llama-server CPU time") from None
