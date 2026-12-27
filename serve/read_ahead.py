"""serve/read_ahead.py - a picture attached in the chat is read while its question is being written.

Mistral 5 Nano's image encoder runs on the CPU: starting it and reading a photo take 10 to 60 seconds, which the answer
waited for after Send.  The page says which pictures its box holds (POST /api/pictures); each is read into Vision's
cache, and the request that brings it finds it there.

It never costs a request its place: a picture is read only while nothing runs, and when a request waits that doesn't
bring it, the encoder ends at once and the picture waits for the next quiet moment (or for its own request).  A picture
taken out of the box ends its reading too, and the encoder with it, whose RAM is free again.  On a GPU an encoder reads
in a second or two, in memory the model lends it: nothing is read ahead there."""
from __future__ import annotations

import contextlib
import threading

MAX_WAITING = 64      # pictures kept waiting: as many as Vision keeps read
TRIES = 3             # readings begun for one picture and given up to other requests; then its own request reads it


class Picture:
    def __init__(self, key: str, data: bytes):
        self.key, self.data, self.who, self.tries = key, data, set(), 0


class ReadAhead:
    def __init__(self, svc, poll_s: float = 0.25):
        self.svc, self.poll_s = svc, poll_s
        self.lock = threading.Lock()
        self.waiting: dict[str, Picture] = {}     # the pictures in the pages' boxes, not read yet
        self.claimed: dict[str, int] = {}         # the pictures of requests waiting for their turn
        self.thread = None
        self.closed = False

    def on(self) -> bool:
        """Whether pictures are read ahead here: the image encoder is there, and on the CPU."""
        return bool(getattr(self.svc.vision, "on_cpu", False)) and not self.closed

    # ---------------------------------------------------------------------------------------- what the page says
    def want(self, who: str, source: str) -> str:
        """A picture put in a page's box, as the data: URL its request will bring ("who": the page's name for it) ->
        "ready" (read already), "reading" (now, or at the next quiet moment) or "off"."""
        if not self.on():
            return "off"
        if not source.startswith("data:image/"):       # (never an address or a path: nothing is fetched for a box)
            raise ValueError("a picture is a data:image/ URL")
        v = self.svc.vision
        data = v.normalize(v.load(source))
        key = v.key_of(data)
        if key in v.cache:
            return "ready"
        with self.lock:
            p = self.waiting.get(key)
            if p is None:
                if len(self.waiting) >= MAX_WAITING:
                    return "off"
                p = self.waiting[key] = Picture(key, data)
            p.who.add(who)
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="read-ahead", daemon=True)
                self.thread.start()
        return "reading"

    def drop(self, who) -> None:
        """Pictures taken out of a page's box: one that no other box holds is not read, or no longer."""
        gone = set(who)
        with self.lock:
            for key, p in list(self.waiting.items()):
                p.who -= gone
                if not p.who and key not in self.claimed:
                    del self.waiting[key]

    # ---------------------------------------------------------------------------------------- what a request says
    @contextlib.contextmanager
    def request(self, sources, cancel=None):
        """Around a request's pictures, from before its turn until they are read: the reading of one of them goes on
        while the request waits.  A request stopped meanwhile takes its pictures with it."""
        v, keys = self.svc.vision, set()
        if self.on():
            for s in sources:
                with contextlib.suppress(ValueError):    # (one that can't be read: the request says so)
                    if s.startswith("data:"):
                        keys.add(v.key_of(v.normalize(v.load(s))))
        with self.lock:
            for k in keys:
                self.claimed[k] = self.claimed.get(k, 0) + 1
        try:
            yield
        finally:
            with self.lock:
                for k in keys:
                    self.claimed[k] -= 1
                    if not self.claimed[k]:
                        del self.claimed[k]
                        self.waiting.pop(k, None)

    @contextlib.contextmanager
    def stoppable(self, stop):
        """An encoder on the CPU ends when `stop()` says so, also in the middle of a picture: the encode inside raises.
        It starts again with the next picture."""
        v = self.svc.vision
        if not getattr(v, "on_cpu", False):
            yield
            return
        done, ended = threading.Event(), []

        def watch():
            while not done.wait(0.1):
                if stop():
                    ended.append(True)
                    v.abort()
        t = threading.Thread(target=watch, name="read-ahead-stop", daemon=True)
        t.start()
        try:
            yield
        finally:
            done.set()
            t.join()
            if ended:
                v.settle_aborted()

    # ---------------------------------------------------------------------------------------- the reading
    def _others_wait(self, key: str) -> bool:
        return bool(self.svc.fifo.waiting()) and key not in self.claimed

    def _leave(self, key: str) -> bool:
        return self.closed or key not in self.waiting or self._others_wait(key)

    def _next(self) -> Picture | None:
        with self.lock:
            if self.closed:
                self.waiting.clear()
            # (a request's own first: it waits for them)
            p = next((p for k, p in self.waiting.items() if k in self.claimed), None) or \
                next(iter(self.waiting.values()), None)
            if p is None:
                self.thread = None
            return p

    def _quiet(self) -> bool:
        svc = self.svc
        return not (svc.reloading() or svc.tuning() or svc.updater.busy())

    def _run(self):
        pause = threading.Event()
        while self._next() is not None:
            if not self._quiet() or not self.svc.fifo.acquire(blocking=False):
                pause.wait(self.poll_s)
                continue
            try:
                self._read_all()
            except Exception as e:  # noqa: BLE001 - (its request reads it again and says what is wrong)
                print(f"[mantissa] images: a picture could not be read ahead ({e})", flush=True)
                with self.lock:
                    self.waiting.clear()
            finally:
                self.svc.fifo.release()
            pause.wait(self.poll_s)                      # (a request that waits takes its turn first)

    def _read_all(self):
        """The pictures one after the other with one start of the encoder, while no other request waits."""
        v = self.svc.vision
        with v.active():
            while True:
                with self.lock:
                    p = next((p for k, p in self.waiting.items() if k in self.claimed), None) or \
                        next(iter(self.waiting.values()), None)
                if p is None or self._leave(p.key):
                    return
                p.tries += 1
                try:
                    with self.stoppable(lambda: self._leave(p.key)):
                        v.encode_data(p.data, p.key)
                except (ValueError, RuntimeError, OSError):
                    if self._others_wait(p.key) and p.tries < TRIES:
                        return                           # (given up to a request: again at the next quiet moment)
                with self.lock:
                    self.waiting.pop(p.key, None)

    def close(self):
        self.closed = True
