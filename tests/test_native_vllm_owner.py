"""Actual native C owner plus actual Rust composer and original ELF metadata."""
from pathlib import Path
from tests.rust_runtime import native_library, os_library
import subprocess
import tempfile
import unittest

from serve.image.vllm_programs import collect


class NativeVllmOwner(unittest.TestCase):
    def test_independent_requests_share_only_ordered_scratch_and_fail_before_post(self):
        sources=collect(['/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8/kernel-capture',
            '/workspaces/kernels/20261103T040556Z-compose-batch'],'/workspaces/modelos/assets/native-fault-r2')
        with tempfile.TemporaryDirectory(prefix='modelos-native-vllm-owner-') as directory:
            out=Path(directory);library=out/'libmodelos_gpu_native.rlib'
            native_library(str(library), crate_name='modelos_gpu_native')
            subprocess.run(['rustc','--edition=2021','--crate-type','staticlib','-O',
                'serve/gpu-native/examples/vllm-ffi-fixture.rs','--extern','modelos_gpu_native='+str(library),
                '-o',str(out/'libfixture.a'), '-Ldependency='+str(Path(str(library)).parent), '-Cpanic=abort'],check=True)
            source=Path('serve/engine/native-owner.c').read_text()
            start=source.index('static const char *const source_vllm_roles[SOURCE_PROGRAM_ROLES]')
            stop=source.index(';',start)+1
            (out/'owner-roles.h').write_text(source[start:stop].replace('source_vllm_roles','source_roles'))
            (out/'catalog').write_text(''.join(f"{r['role']} {r['origin']} {r['entry']} {r['path']} {r['dynamic_shared']}\n"
                for r in sources if not r.get('function_only')))
            subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-I.','-I'+str(out),
                'serve/gpu-native/tests/vllm_owner.c',str(out/'libfixture.a'),
                '-Wl,--gc-sections','-ldl','-lpthread','-lm',
                '-o',str(out/'owner')],check=True)
            run=subprocess.run([str(out/'owner'),str(out/'catalog')],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            print(run.stdout,end='')
            self.assertIn('C_NATIVE_VLLM_OWNER PASS',run.stdout)


if __name__=='__main__':unittest.main()
