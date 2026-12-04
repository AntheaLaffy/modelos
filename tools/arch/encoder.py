# SPDX-License-Identifier: MIT
"""Pass architecture declarations to the shared Rust MOSARC01 encoder."""
from pathlib import Path
import atexit, json, os, subprocess

_executable = None


def compiler(env=None):
    global _executable
    if _executable is None:
        env = {'CARGO_BUILD_JOBS': '4', **(os.environ if env is None else env)}
        executable = env.get('MODELOS_ARCH_COMPILER')
        if executable is None:
            root = Path(__file__).resolve().parents[2]
            build = subprocess.run(['cargo', 'build', '--release', '--message-format=json',
                                    '--manifest-path', str(root / 'tools/arch/Cargo.toml')],
                                   env=env, check=True, stdout=subprocess.PIPE)
            executable = next(row['executable'] for line in build.stdout.splitlines()
                              if (row := json.loads(line)).get('target', {}).get('name') == 'modelos-arch-host'
                              and row.get('executable'))
        # Hold the executable inode while other builds reuse the Cargo slot.
        _executable = open(executable, 'rb')
        atexit.register(_executable.close)
    return f'/proc/{os.getpid()}/fd/{_executable.fileno()}'


def graph(facts, buffers, stages, name_order=None, shapes=()):
    return subprocess.run([compiler(), 'encode'], check=True, stdout=subprocess.PIPE,
                          input=json.dumps((facts, buffers, stages, name_order, shapes)).encode()).stdout
