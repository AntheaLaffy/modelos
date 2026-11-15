"""Original program inputs and family admission, CPU only; no new capture."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from kernels.capture.image.paged_programs import (CONFIGURATION, FAMILY, SPECS, collect,
    prepare, validate_configuration, validate_programs)

DIRECTORIES = [Path('/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r8/kernel-capture'),
               Path('/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7/kernel-capture'),
               Path('/workspaces/kernels/20261103T040556Z-compose-batch')]
FAULT = Path('/workspaces/modelos/assets/native-fault-r2')


class OriginalVllmPrograms(unittest.TestCase):
    def test_actual_original_catalogue_pack_preserves_every_identity_and_resource(self):
        config = json.loads(Path('/workspaces/models/qwen3-8b-hf/config.json').read_text())
        validate_configuration(config)
        with tempfile.TemporaryDirectory() as temporary:
            result = prepare(DIRECTORIES, FAULT, Path(temporary)/'programs')
            self.assertEqual(len(result['programs']), 22)
            self.assertEqual(len({s['origin'] for s in result['programs']}), 18)
            self.assertEqual(result['family'], FAMILY)
            self.assertEqual(len(validate_programs(result, config)), 22)
            payload = Path(temporary)/'programs/programs.bin'
            with payload.open('rb') as stream:
                for row in result['programs']:
                    stream.seek(row['offset'])
                    data = stream.read(row['bytes'])
                    original=next(r['path'] for r in collect(DIRECTORIES, FAULT) if r['origin']==row['origin'])
                    self.assertEqual(data, original.read_bytes())
                    self.assertTrue(data.startswith(b'\x7fELF'))
            self.assertEqual(json.loads((payload.parent/'programs.json').read_text()), result)

    def test_wrong_family_missing_or_changed_resource_cannot_enter_the_catalogue(self):
        base = dict(format='modelos-native-programs-v1', family=FAMILY, programs=list(SPECS))
        for key, value in [('origin', 'foreign/module.cubin'), ('entry', 'wrong-entry'), ('parameter_bytes', 120),
                           ('shared_section_bytes', 0), ('local_bytes', 1), ('dynamic_shared', 0),
                           ('imports', []), ('role', 'embedding')]:
            candidate = copy.deepcopy(base)
            candidate['programs'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_programs(candidate, CONFIGURATION)
        for change in ('missing', 'duplicate', 'family', 'format'):
            candidate = copy.deepcopy(base)
            if change=='missing': candidate['programs'].pop()
            elif change=='duplicate': candidate['programs'][1]=candidate['programs'][0]
            else: candidate[change]='legacy'
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_programs(candidate, CONFIGURATION)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'Missing original'):
                collect([temporary], FAULT)

    def test_exact_8b_configuration_rejects_other_models_and_semantic_changes(self):
        validate_configuration(CONFIGURATION)
        for key, value in [('num_hidden_layers', 28), ('hidden_size', 1024), ('num_key_value_heads', 16),
                           ('head_dim', 64), ('max_position_embeddings', 8192), ('rms_norm_eps', 1e-5),
                           ('rope_theta', 10000), ('tie_word_embeddings', 0), ('attention_bias', True),
                           ('use_sliding_window', True), ('rope_scaling', {}), ('sliding_window', 4096),
                           ('dtype', 'float16'), ('num_hidden_layers', True), ('hidden_act', 'gelu')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_configuration(dict(CONFIGURATION, **{key:value}))


if __name__ == '__main__':
    unittest.main()
