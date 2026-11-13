"""Real C/Rust owner interface checks, without CUDA or a second kernel build."""
from pathlib import Path
import hashlib
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VllmOwnerAbiTests(unittest.TestCase):
    def test_real_c_caller_validates_full_plans_and_publication_failures(self):
        with tempfile.TemporaryDirectory(prefix='modelos-vllm-owner-') as directory:
            out = Path(directory)
            library = out / 'libmodelos_gpu_native.rlib'
            subprocess.run(['rustc', '--edition=2021', '--crate-name', 'modelos_gpu_native',
                            '--crate-type', 'rlib', '-O', 'serve/gpu-native/src/lib.rs',
                            '-o', str(library)], cwd=ROOT, check=True)
            subprocess.run(['rustc', '--edition=2021', '--crate-type', 'cdylib', '-O',
                            'serve/gpu-native/examples/vllm-ffi-fixture.rs', '--extern',
                            'modelos_gpu_native='+str(library), '-o', str(out/'libvllm_fixture.so')],
                           cwd=ROOT, check=True)
            subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT), 'serve/gpu-native/tests/vllm_ffi.c',
                            '-L', str(out), '-lvllm_fixture', '-Wl,-rpath,'+str(out),
                            '-o', str(out/'owner')], cwd=ROOT, check=True)
            # Original retained resources only: no recapture, compilation or
            # substitute cache cubin. SHA index checks exact input bytes.
            roots = [Path('/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8/kernel-capture'),
                     Path('/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7/kernel-capture'),
                     Path('/workspaces/kernels/20261103T040556Z-compose-batch')]
            catalog = {}
            for root in roots:
                for path in sorted(root.glob('module-*.cubin')):
                    catalog.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
            self.assertGreater(len(catalog), 16, 'original production resources required')
            (out/'catalog').write_text(''.join(f'{sha} {path}\n' for sha, path in catalog.items()))
            result = subprocess.run([str(out/'owner'), str(out/'catalog')], capture_output=True, text=True)
            print(result.stdout, end='')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('C_ABI PASS', result.stdout)
            self.assertIn('C_META PASS', result.stdout)
            self.assertIn('C_BANK PASS', result.stdout)
            from serve.image.vllm_programs import SPECS
            actual = set()
            for line in result.stdout.splitlines():
                if line.startswith('C_ENTRY '):
                    _, sha, name, *numbers = line.split()
                    actual.add((sha, name, *map(int, numbers)))
            expected = {(s['sha256'], s['entry'], s['parameter_bytes'],
                         s['shared_section_bytes'], s['local_bytes'], s['dynamic_shared'])
                        for s in SPECS if not s.get('function_only')}
            self.assertEqual(actual, expected)
            symbols = subprocess.run(['nm', '-g', '--defined-only', str(library)],
                                     capture_output=True, text=True, check=True).stdout
            for name in ('mos_native_vllm8b_arena_bytes_v1', 'mos_native_vllm8b_arena_align_v1',
                         'mos_native_vllm8b_compose_step_v1', 'mos_native_vllm8b_prepare_metadata_v1',
                         'mos_native_vllm8b_bind_metadata_v1', 'mos_native_vllm8b_resolve_call_v1'):
                self.assertIn(name, symbols)
                self.assertIn(name, (ROOT/'kernel/role/build-runtime.sh').read_text())
            subprocess.run(['bash', '-n', 'kernel/role/build-runtime.sh'], cwd=ROOT, check=True)


if __name__ == '__main__':
    unittest.main()
