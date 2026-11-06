"""Own and reap client subtrees before a guest reservation is released."""

from contextlib import contextmanager
import os
import ctypes
import signal
import subprocess
import time


def own_descendants():
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "Cannot own client descendants")


def stop_group(child, grace=3):
    # Do this even if the parent exited: an orphaned loadgen may still own pgid.
    def send(number):
        try:
            os.killpg(child.pid, number)
            return True
        except ProcessLookupError:
            return False

    if send(signal.SIGTERM):
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if child.poll() is not None:
                reap_group(child.pid)
            if not send(0):
                break
            time.sleep(0.02)
        send(signal.SIGKILL)
    child.wait(timeout=grace)
    deadline = time.monotonic() + grace
    while send(0) and time.monotonic() < deadline:
        reap_group(child.pid)
        time.sleep(0.02)
    reap_group(child.pid)
    if send(0):
        raise RuntimeError("Client process group could not be reaped")


def reap_group(group):
    while True:
        try:
            pid, _ = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


@contextmanager
def client_group(command, **options):
    own_descendants()
    child = subprocess.Popen(command, start_new_session=True, **options)
    try:
        yield child
    finally:
        stop_group(child)


def run_client(command, *, timeout, **options):
    with client_group(command, **options) as child:
        code = child.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, command)
