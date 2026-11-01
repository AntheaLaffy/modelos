#!/usr/bin/env python3
"""Harness regression simulation only: no builds, model export, guest or GPU."""
import errno
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

repo = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location('runner_under_test', repo/'tests/run.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
checks = []
print('HARNESS SIMULATION ONLY: injected errors and synthetic receipts in temporary directories; no hardware execution.')
with tempfile.TemporaryDirectory(prefix='modelos-collection-regression-') as temporary:
    for case in ('copy_enospc', 'empty_suite', 'truncated_evidence'):
        print('SIMULATION_CASE', case, 'hardware_run=false')
        root = Path(temporary)/case
        m.REPO = root/'repository'
        m.REPO.mkdir(parents=True)
        def scoped_path(value='.'):
            return root/'build' if str(value) == '/workspaces/build/tests' else Path(value)
        m.Path = scoped_path
        def output(args, **kwargs):
            value = 'f'*40+'\n' if 'rev-parse' in args else ('fixture-host\n' if args == ['hostname'] else '')
            return value if kwargs.get('text') else value.encode()
        def clone(source, dest, revision):
            dest.mkdir(parents=True)
            if dest.name == 'repository':
                (dest/'kernel').mkdir()
                (dest/'kernel/sources.env').write_text('LINUX_COMMIT=fixture\n')
                (dest/'docs/minimal-serve').mkdir(parents=True)
                (dest/'docs/minimal-serve/reference.json').write_text('{"revision":"fixture"}')
        m.clone = clone
        def inner(args, **kwargs):
            generated = Path(args[-2])/'repository/docs/test-results'
            evidence = generated/'evidence'
            evidence.mkdir(parents=True)
            for suite in ('unit', 'kernel', 'integration'):
                data = dict(suite=suite, status='pass', seconds=0.1)
                text = '' if case == 'empty_suite' and suite == 'integration' else json.dumps(data)
                (generated/(suite+'.json')).write_text(text)
            (evidence/'integration-static.json').write_text('' if case == 'truncated_evidence' else '{"static_status":"pass"}')
            (evidence/'integration-results.json').write_text('{"pass":true}')
            return 1 if case == 'empty_suite' else 0
        m.sp = SimpleNamespace(check_output=output, run=lambda *a, **k: None, call=inner, STDOUT=-2)
        def no_space(*args, **kwargs):
            raise OSError(errno.ENOSPC, 'injected collection failure')
        with patch.object(m.shutil, 'copytree', no_space if case == 'copy_enospc' else m.shutil.copytree):
            assert m.outside('all') == 1
        receipts = list((m.REPO/'docs/test-results').glob('*/run.json'))
        assert len(receipts) == 1
        receipt = json.loads(receipts[0].read_text())
        assert receipt['status'] == 'fail' and receipt.get('collection_errors'), receipt
        folder = receipts[0].parent
        assert not (folder/'.collection-reserve').exists()
        assert 'test/infrastructure' in (folder/'owner-handoff.md').read_text()
        for path in folder.rglob('*.json'):
            json.loads(path.read_text())
        if case == 'empty_suite':
            suite = json.loads((folder/'integration.json').read_text())
            assert suite['seconds'] is None and suite['phase'] == 'result_collection'
            assert (folder/'integration.json.partial').read_bytes() == b''
        if case == 'truncated_evidence':
            assert (folder/'evidence/integration-static.json.partial').read_bytes() == b''
        checks.append(case)
print(json.dumps(dict(validation='harness_error_injection', hardware_run=False,
                      passed_cases=checks, passed=True), indent=2))
