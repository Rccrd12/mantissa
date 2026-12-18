"""serve/sandbox_python/sitecustomize.py - what Python runs first in Mantissa's sandbox for commands (serve/sandbox.py
puts this folder first on PYTHONPATH there, and nowhere else).

From Python 3.12.4 and 3.13 (CVE-2024-4030), on Windows os.mkdir(path, 0o700) gives the new folder an access list of
its own, protected, that lets in SYSTEM, the Administrators and its owner only.  An AppContainer isn't any of them: the
command makes the folder and then can't write in it nor remove it.  tempfile.mkdtemp() asks for 0o700, and pip makes all
its folders with it (pip-unpack-, pip-target-, pip-build-env-...): every pip install failed with "[Errno 13] Permission
denied" on the first file it wrote.  Here such a folder takes the access list of the folder it is in, as on Python
3.12.3, which in the sandbox is the chat's folder or its temporary one: the user's and the sandbox's, nobody else's.

The user's own sitecustomize, when Python has one further on sys.path, still runs after this.
"""
import os
import sys


def _mkdir_for_the_sandbox():
    if os.name != "nt" or getattr(os.mkdir, "_mantissa_sandbox", False):
        return
    plain = os.mkdir

    def mkdir(path, mode=0o777, *, dir_fd=None):
        return plain(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)
    mkdir._mantissa_sandbox = True
    mkdir.__doc__ = plain.__doc__
    os.mkdir = mkdir


def _the_users_own():
    """The next sitecustomize on sys.path, the one this file hides."""
    import importlib.machinery
    import importlib.util
    here = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
    rest = [p for p in sys.path if os.path.normcase(os.path.abspath(p or os.curdir)) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["sitecustomize"] = module
    spec.loader.exec_module(module)


_mkdir_for_the_sandbox()
try:
    _the_users_own()
except Exception:                       # (as Python itself does with a sitecustomize that fails: it goes on)
    pass
