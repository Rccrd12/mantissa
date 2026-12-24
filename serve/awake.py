"""serve/awake.py - the PC stays awake while an answer is written (Settings > Chat defaults > Keep the PC awake while it
answers): Windows puts a PC nobody touches to sleep, and a long answer ended there.  Only the sleep by itself is held
off: the screen still turns off, and Sleep in the Start menu or a closed lid still work.

Windows ties the request to the thread that makes it (SetThreadExecutionState), so one thread of its own holds it while
any request runs or waits, and LINGER_S more: an app's next step often follows its last within seconds."""
from __future__ import annotations

import contextlib
import sys
import threading
import time

LINGER_S = 120.0


def _windows():
    """Windows' hold(on), or None elsewhere."""
    if sys.platform != "win32":
        return None
    import ctypes
    state = ctypes.windll.kernel32.SetThreadExecutionState
    state.argtypes, state.restype = [ctypes.c_uint], ctypes.c_uint
    continuous, system = 0x80000000, 0x00000001
    return lambda on: state(continuous | system if on else continuous)


class Awake:
    def __init__(self, hold=None, on: bool = True, linger_s: float = LINGER_S):
        self._hold, self.on, self._linger = hold, on, linger_s
        self._n, self._until = 0, 0.0                  # requests now; after the last one, held until then
        self._cond = threading.Condition()
        self._thread = None

    @classmethod
    def for_this_pc(cls, on: bool = True) -> "Awake":
        return cls(_windows(), on)

    @property
    def supported(self) -> bool:
        return self._hold is not None

    def set(self, on: bool) -> None:
        with self._cond:
            self.on = on
            self._cond.notify()

    @contextlib.contextmanager
    def answering(self):
        """Around a request, from its place in the queue to its end."""
        if not self.supported:
            yield
            return
        with self._cond:
            self._n += 1
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="mantissa-awake")
                self._thread.start()
            self._cond.notify()
        try:
            yield
        finally:
            with self._cond:
                self._n -= 1
                self._until = time.monotonic() + self._linger
                self._cond.notify()

    def _run(self):
        held = False
        while True:
            with self._cond:
                while True:
                    left = self._until - time.monotonic()
                    want = self.on and (self._n > 0 or (held and left > 0))
                    if want != held:
                        break
                    self._cond.wait(left if held and not self._n else None)
            try:
                self._hold(want)
            except Exception as e:  # noqa: BLE001 - the answer goes on, awake or not
                print(f"[mantissa] keeping the PC awake: {e}", flush=True)
            held = want
