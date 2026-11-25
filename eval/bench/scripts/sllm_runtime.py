"""Local deployment helpers for the installed ServerlessLLM 0.8 backend."""
import importlib
import importlib.util
import sys
import types
from pathlib import Path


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
