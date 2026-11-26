#!/usr/bin/env python3
"""Native RQ1 deployment: canonical checkpoint stores and logical model aliases.

Run --prepare-only with writable storage before replay. Replays reuse those
files and aliases; the native controller still registers one logical model per
RQ1 ID. The RQ1 worker hook preserves the corpus's pre-rendered prompts.
"""
import importlib.util
import os
from pathlib import Path
from sllm_runtime import convert_model

spec = importlib.util.spec_from_file_location(
    'native_sllm', Path(__file__).with_name('sllm-native-server.py'))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class RQ1Cluster(native.Cluster):
    def prepare_store(self):
        storage = Path(self.cfg['storage'])
        os.environ['STORAGE_PATH'] = str(storage)
        spec = importlib.util.spec_from_file_location(
            'sllm_component', Path(__file__).with_name('sllm-transformers-server.py'))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.ensure_store(storage, Path(self.cfg['job_root']) / 'sllm-native-store-runtime')
        canonical = {model['canonical_name']: model['path']
                     for model in self.cfg['cluster_models']}
        for name, source in canonical.items():
            convert_model(storage, name, source)
        for model in self.cfg['cluster_models']:
            alias = storage / 'transformers' / model['name']
            if not alias.exists() and not alias.is_symlink():
                alias.symlink_to(model['canonical_name'], target_is_directory=True)


native.Cluster = RQ1Cluster

if __name__ == '__main__':
    native.main()
