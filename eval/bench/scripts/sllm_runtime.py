"""Local deployment helpers for the installed ServerlessLLM 0.8 backend."""
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path


def ray_tmpdir(job):
    """Keep Ray's Unix socket addresses short and its logs in the job."""
    target = job / 'sllm-native-ray'
    target.mkdir(exist_ok=True)
    alias = Path(tempfile.mkdtemp(prefix='sr-', dir='/tmp')) / 'data'
    alias.symlink_to(target, target_is_directory=True)
    (job / 'sllm-ray-path.json').write_text(
        json.dumps({'alias': str(alias), 'directory': str(target)}, indent=2) + '\n')
    return str(alias)


def ensure_local_hosts(job, source_etc=Path('/etc')):
    """Give Ray a localhost entry when the stock read-only root lacks hosts.

    Keep the original /etc contents and add only local name resolution in this
    process's mount namespace. The base filesystem and sibling processes stay
    as they were; Ray children inherit the prepared namespace.
    """
    if (source_etc / 'hosts').is_file():
        return
    runtime = job / 'sllm-native-etc'
    shutil.copytree(source_etc, runtime, symlinks=True, dirs_exist_ok=True)
    (runtime / 'hosts').write_text('127.0.0.1 localhost\n::1 localhost\n')
    os.unshare(os.CLONE_NEWNS)
    subprocess.run(['mount', '--make-rprivate', '/'], check=True)
    subprocess.run(['mount', '--bind', str(runtime), '/etc'], check=True)


def transformers_imports():
    # Upstream backends/__init__.py eagerly imports its optional vLLM backend.
    # Keep the real Transformers backend usable without installing an unused
    # vLLM/Torch stack. Model classes and backend methods remain upstream's.
    if importlib.util.find_spec('vllm') is not None or 'sllm.backends' in sys.modules:
        return
    root = Path(importlib.util.find_spec('sllm').origin).parent / 'backends'
    package = types.ModuleType('sllm.backends')
    package.__path__ = [str(root)]
    package.__package__ = 'sllm.backends'

    def backend(name):
        modules = {'TransformersBackend': 'transformers_backend',
                   'VllmBackend': 'vllm_backend', 'DummyBackend': 'dummy_backend'}
        if name not in modules:
            raise AttributeError(name)
        return getattr(importlib.import_module('sllm.backends.' + modules[name]), name)

    package.__getattr__ = backend
    sys.modules['sllm.backends'] = package


def convert_model(storage, name, source):
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sllm_store.transformers import save_model
    target = storage / 'transformers' / name
    if not (target / 'tensor_index.json').exists():
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype='bfloat16')
        save_model(model, str(target))
        AutoTokenizer.from_pretrained(source).save_pretrained(target / 'tokenizer')
        del model
        gc.collect()
