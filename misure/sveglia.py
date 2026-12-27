"""sveglia.py - how late an ordinary thread wakes, in ms, until its input closes: what typing feels while the engine writes."""
import ctypes
import json
import os
import sys
import threading
import time

if os.name == "nt":
    ctypes.windll.winmm.timeBeginPeriod(1)
end = threading.Event()
threading.Thread(target=lambda: (sys.stdin.read(), end.set()), daemon=True).start()
late = []
while not end.is_set():
    t = time.perf_counter()
    time.sleep(0.005)
    late.append((time.perf_counter() - t) * 1000 - 5)
late.sort()
print(json.dumps({"wake_p50": round(late[len(late) // 2], 2), "wake_p99": round(late[int(0.99 * (len(late) - 1))], 2),
                  "wake_max": round(late[-1], 2)} if late else {}))
