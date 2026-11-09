"""Focused job-pipeline regressions; no guest or GPU is required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


class GuestFaultReview(unittest.TestCase):
    def test_fatal_after_ready_interrupts_blocked_client_and_reaps_children(self):
        script = r'''
import json, os, signal, sys, threading, time
from pathlib import Path
from serve.eval.process import GuestFaultWatch, GuestFault, client_group
root=Path(sys.argv[1]); log=root/"eval-boot.log"
log.write_text("SERVE_READY port=8000\n")
watch=GuestFaultWatch(log).start()
def crash():
    time.sleep(.15)
    with log.open("a") as out: out.write("ROLE_RUNTIME_");out.flush()
    time.sleep(.15)
    with log.open("a") as out: out.write("ERROR stage=Step status=-5\n");out.flush()
thread=threading.Thread(target=crash);thread.start()
started=time.monotonic()
try:
    with client_group([sys.executable,"-c","import os,time;os.fork();time.sleep(60)"]) as client:
        pid=client.pid
        client.wait(timeout=60)
except GuestFault as error:
    assert "ROLE_RUNTIME_ERROR" in str(error), str(error)
else: raise AssertionError("fatal marker did not interrupt client")
finally: watch.close();thread.join()
assert time.monotonic()-started<5
try: os.killpg(pid,0)
except ProcessLookupError: pass
else: raise AssertionError("client descendants still running")
assert json.loads((root/"guest-fault.json").read_text())["marker"]=="ROLE_RUNTIME_ERROR"
'''
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-c", textwrap.dedent(script), folder], check=True, timeout=10)

    def test_observation_can_end_before_an_intentional_guest_halt(self):
        from serve.eval.process import GuestFaultWatch
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"eval-boot.log";path.write_text("SERVE_READY port=8000\n")
            watch=GuestFaultWatch(path).start();watch.close()
            with path.open("a") as out:out.write("ROLE_EXCEPTION intentional NMI\n")
            self.assertFalse((path.parent/"guest-fault.json").exists())
