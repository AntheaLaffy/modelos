"""Host observation plumbing without CUDA or replacement model arithmetic."""
import ctypes
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class KernelCapture(unittest.TestCase):
    def test_wrapper_keeps_stock_command_and_selects_observers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scripts = root / 'repo/eval/bench/scripts'
            scripts.mkdir(parents=True)
            hooks = root / 'repo/kernels/capture/recording'
            hooks.mkdir(parents=True)
            (hooks/'sitecustomize.py').write_text('')
            baseline = scripts / 'stock.sh'
            baseline.write_text('env > "$CAPTURE_TEST_ENV"\n')
            job = root / 'job'
            job.mkdir()
            shutil.copyfile(ROOT / 'eval/bench/scripts/kernel-capture.sh', job / 'guest.sh')
            config = dict(library='/existing/observer.so', baseline_script=str(baseline), python_hooks=True, coherent_share=True)
            bin_dir = root / 'bin'
            bin_dir.mkdir()
            mount = bin_dir / 'mount'
            mount.write_text('#!/bin/bash\nprintf \'%s\\n\' "$@" > "$CAPTURE_TEST_MOUNT"\n')
            mount.chmod(0o755)
            (job / 'inputs.json').write_text(json.dumps(dict(perf=dict(timeline_capture=config))))
            destination = root / 'environment'
            # No loader sees the fake library: only shell builtins run after
            # preloading is selected, until the stock shell is executed.
            result = subprocess.run(['bash', str(job / 'guest.sh')], env={**os.environ,
                'CAPTURE_TEST_ENV': str(destination), 'CAPTURE_TEST_MOUNT': str(root / 'mount-arguments'),
                'PATH': str(bin_dir)+':'+os.environ['PATH']}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            environment = dict(line.split('=', 1) for line in destination.read_text().splitlines() if '=' in line)
            self.assertEqual((root / 'mount-arguments').read_text().splitlines(),
                             ['-t', '9p', '-o', 'trans=virtio,version=9p2000.L,msize=512000,cache=none', 'job', str(job)])
            self.assertEqual(environment['MODELOS_CAPTURE_LIBRARY'], config['library'])
            self.assertEqual(environment['MODELOS_GRAPH_CAPTURE'], '1')
            self.assertEqual(environment['MODELOS_KERNEL_CAPTURE'], str(job / 'kernel-capture'))
            self.assertTrue(environment['PYTHONPATH'].startswith(str(root / 'repo/kernels/capture/recording')))
            self.assertEqual((job / 'kernel-capture/phase').read_text(), 'startup')

    def test_triton_records_original_launch_without_compiler_digest(self):
        class Compiled:
            def _init_handles(self):
                pass

        def source(x):
            return x

        compiled = Compiled()
        compiled.function = 123
        compiled.name = 'production_entry'
        compiled.asm = dict(cubin=b'original cubin', ptx='original ptx')
        compiled.src = SimpleNamespace(fn=SimpleNamespace(fn=source, arg_names=['x']),
                                       signature={'x': '*bf16'}, constants={})
        compiled.metadata = SimpleNamespace(num_warps=4, shared=0, _asdict=lambda: {})
        compiled.n_regs = 24
        compiled._run = lambda *args, **kwargs: args
        observer = SimpleNamespace(**{name: (lambda *args: None) for name in
            ['modelos_bind_function', 'modelos_begin_module_load']})
        observer.modelos_module_load_count = lambda: 1
        observer.modelos_last_loaded_module = lambda: 7
        module = ModuleType('triton.compiler.compiler')
        module.CompiledKernel = Compiled
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'phase').write_text('prefill')
            with patch.dict(sys.modules, {'triton.compiler.compiler': module}), \
                 patch.dict(os.environ, MODELOS_KERNEL_CAPTURE=str(root), MODELOS_GRAPH_CAPTURE='0',
                            MODELOS_CAPTURE_LIBRARY='/selected/observer.so'), \
                 patch.object(ctypes, 'CDLL', return_value=observer) as loader:
                old_path = sys.path[:]
                try:
                    runpy.run_path(str(ROOT / 'kernels/capture/recording/sitecustomize.py'))
                finally:
                    sys.path[:] = old_path
                loader.assert_called_once_with('/selected/observer.so')
                compiled._init_handles()
                args = (1, 2, 3, None, None, None, None, None, None, 456)
                self.assertEqual(compiled._run(*args), args)
                compiled._run(*args)
                (root / 'phase').write_text('decode')
                compiled._run(*args)
            records = [json.loads(line) for line in next(root.glob('triton-*.jsonl')).read_text().splitlines()]
            self.assertEqual([row['phase'] for row in records], ['prefill', 'decode'])
            self.assertEqual(records[0]['module_id'], 7)
            self.assertEqual(records[0]['arguments'], {'x': 456})
            self.assertEqual(records[0]['grid'], [1, 2, 3])
            self.assertEqual(records[0]['block'], [128, 1, 1])
            self.assertEqual((Path(records[0]['artifact']) / 'production_entry.cubin').read_bytes(), b'original cubin')

    def test_inventory_stream_keeps_launch_evidence_and_counts_all_events(self):
        from collections import Counter
        from kernels.capture.recording.inventory import rows
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            events = [dict(event='activity', bytes=4096), dict(event='launch', name='original'),
                      dict(event='activity', bytes=8192), dict(event='module', saved=True)]
            (root/'cupti-11.jsonl').write_text('\n'.join(json.dumps(row) for row in events)+'\n')
            counts = Counter()
            selected = rows(root, 'cupti-*.jsonl', events={'launch','module'}, counts=counts)
            self.assertEqual(sum(counts.values()), 4)
            self.assertEqual([row['event'] for row in selected], ['launch','module'])
            self.assertEqual([row['pid'] for row in selected], [11,11])

    def test_inventory_can_stay_with_its_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'report/inventory.json'
            result = subprocess.run([sys.executable, '-m', 'kernels.capture.recording.inventory',
                                     str(root), '--output', str(output)], cwd=ROOT,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(output.read_text())['module_count'], 0)


if __name__ == '__main__':
    unittest.main()
