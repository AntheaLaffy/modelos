#!/usr/bin/env python3
"""Probe a VM, retain failure evidence, and run an explicit recovery command."""
import argparse
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paths import paths


def stop_group(process, timeout=2):
    """Stop an owned process session, including descendants after its leader exits."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def recovery_command(value):
    command = shlex.split(value) if value is not None else []
    if value is not None and not command:
        raise ValueError('--restart-command must name a command')
    return command


def fetch(url, timeout):
    started = time.monotonic()
    try:
        try:
            reply = urlopen(url, timeout=timeout)
        except HTTPError as error:
            reply = error
        with reply:
            body = reply.read((4 << 20) + 1)
            if len(body) <= (4 << 20) and reply.length not in (None, 0):
                raise ValueError('HTTP response ended before Content-Length')
            result = dict(status=reply.status, body=body[:4 << 20].decode('utf-8', errors='replace'),
                          truncated=len(body) > (4 << 20))
    except (OSError, URLError, HTTPException, ValueError) as error:
        result = dict(status=None, error=str(error))
    return dict(result, elapsed_s=round(time.monotonic() - started, 6))


@contextmanager
def termination_signals():
    """Restore caller handlers after stopping foreground work on INT or TERM."""
    def interrupted(number, frame):
        raise SystemExit(128 + number)
    previous = {number: signal.signal(number, interrupted) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


@termination_signals()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', help='VM HTTP base URL without query or fragment')
    parser.add_argument('--health-path', default='/healthz')
    parser.add_argument('--ready-path', default='/readyz')
    parser.add_argument('--interval', type=float, default=0.5)
    parser.add_argument('--timeout', type=float, default=0.5, help='Timeout per HTTP operation, seconds')
    parser.add_argument('--failures', type=int, default=2, help='Consecutive failed rounds before recovery')
    parser.add_argument('--samples', type=int, default=0, help='Stop after this many rounds; 0 watches continuously')
    parser.add_argument('--evidence-root', type=Path, default=paths['jobs'])
    parser.add_argument('--flight-recorder', type=Path, help='Existing local flight recorder; snapshot its last 1 MiB')
    parser.add_argument('--restart-command', help='Explicit command with arguments, parsed without a shell')
    parser.add_argument('--restart-timeout', type=float, default=5)
    parser.add_argument('--dry-run', action='store_true', help='Probe and save evidence; record recovery without executing it')
    args = parser.parse_args()
    if (any(not math.isfinite(v) or v <= 0 for v in (args.interval, args.timeout, args.restart_timeout))
            or args.failures < 1 or args.samples < 0):
        parser.error('Intervals/timeouts/failures must be positive; samples must be nonnegative')
    if not args.health_path.startswith('/') or not args.ready_path.startswith('/'):
        parser.error('--health-path and --ready-path must start with /')
    try:
        url = urlsplit(args.url)
        url.port  # Validate the externally supplied port before creating evidence.
    except ValueError as error:
        parser.error(str(error))
    if url.scheme not in ('http', 'https') or not url.hostname:
        parser.error('VM URL must use HTTP or HTTPS')
    if '?' in args.url or '#' in args.url:
        parser.error('VM URL must be without query or fragment')
    try:
        command = recovery_command(args.restart_command)
    except ValueError as error:
        parser.error(str(error))
    consecutive, incident, sample = 0, False, 0
    started = time.monotonic()
    try:
        args.evidence_root.mkdir(parents=True, exist_ok=True)
        while args.samples == 0 or sample < args.samples:
            round_start = time.monotonic()
            probes = {name: fetch(args.url.rstrip('/') + path, args.timeout)
                      for name, path in (('health', args.health_path), ('ready', args.ready_path))}
            healthy = all(row['status'] is not None and 200 <= row['status'] < 300 for row in probes.values())
            consecutive = 0 if healthy else consecutive + 1
            sample += 1
            row = dict(sample=sample, healthy=healthy, consecutive_failures=consecutive, probes=probes,
                       elapsed_s=round(time.monotonic() - started, 6))
            if healthy:
                incident = False
            elif consecutive >= args.failures and not incident:
                incident = True
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
                evidence = args.evidence_root / ('watchdog-' + stamp)
                evidence.mkdir()
                row.update(evidence=str(evidence), dry_run=args.dry_run, recovery_argv=command)
                # Keep the probes even if later evidence collection fails.
                (evidence / 'health.json').write_text(json.dumps(row, indent=2) + '\n')
                for name in ('modelos_stats', 'metrics'):
                    snapshot = fetch(args.url.rstrip('/') + '/' + name, args.timeout)
                    (evidence / (name + '.json')).write_text(json.dumps(snapshot, indent=2) + '\n')
                if args.flight_recorder:
                    try:
                        with args.flight_recorder.open('rb') as stream:
                            stream.seek(0, 2)
                            size = stream.tell()
                            stream.seek(max(0, size - (1 << 20)))
                            (evidence / 'flight-recorder.bin').write_bytes(stream.read(1 << 20))
                        row['flight_recorder'] = dict(path=str(args.flight_recorder), bytes=size,
                                                     offset=max(0, size - (1 << 20)))
                    except OSError as error:
                        row['flight_recorder'] = dict(error=str(error))
                try:
                    if command and not args.dry_run:
                        with (evidence / 'recovery.log').open('xb') as log:
                            run = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            try:
                                row['recovery_returncode'] = run.wait(timeout=args.restart_timeout)
                            finally:
                                stop_group(run)
                except (OSError, subprocess.TimeoutExpired) as error:
                    row['recovery_error'] = str(error)
                except (KeyboardInterrupt, SystemExit):
                    row['recovery_error'] = 'Recovery interrupted'
                    raise
                finally:
                    (evidence / 'incident.json').write_text(json.dumps(row, indent=2) + '\n')
            print(json.dumps(row), flush=True)
            if args.samples == 0 or sample < args.samples:
                time.sleep(max(0, args.interval - (time.monotonic() - round_start)))
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        print(json.dumps(dict(error=str(error))), file=sys.stderr)
        return 1
    return 0 if healthy else 1


if __name__ == '__main__':
    raise SystemExit(main())
