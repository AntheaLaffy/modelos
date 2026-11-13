"""Producer plumbing only: opaque CPU buffers never qualify CUDA numerics."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serve.eval.producer import freeze, execute
from serve.image.vllm_programs import CONFIGURATION, FAMILY
from serve.image.vllm_image import ROTARY_SOURCE_CLASS
from tools.paths import paths

producer=importlib.import_module('serve.gpu-native.rotary_producer')


class RotaryProducer(unittest.TestCase):
    def test_actual_freeze_and_worker_plan_select_only_original_constructor(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);configuration=root/'config.json'
            configuration.write_text(json.dumps(CONFIGURATION))
            original=dict(format=producer.FORMAT,configuration=str(configuration))
            frozen=freeze(original,root)
            configuration.write_text('{}')
            self.assertEqual(json.loads(Path(frozen['configuration']).read_text()),CONFIGURATION)
            plan=producer.plan(frozen,root/'worker')
            self.assertEqual(plan['argv'][2:4],['--rotary-engine','vllm8b'])
            self.assertEqual(plan['argv'][-1],str(root/'worker/data/rotary'))
            self.assertEqual(plan['argv'][0],str(paths['venvs']/'perf-vllm/bin/python'))
            self.assertIn('--model-configuration',plan['argv'])
            for invalid in (dict(original,format='wrong'),original):
                with self.assertRaises(ValueError):freeze(invalid,root)

    def test_actual_executor_success_and_failure_keep_outputs_without_a_gpu(self):
        for success in (True,False):
            with self.subTest(success=success),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);configuration=root/'config.json'
                configuration.write_text(json.dumps(CONFIGURATION))
                config=freeze(dict(format=producer.FORMAT,configuration=str(configuration)),root)
                commands=[]
                class FakeVm:
                    def __enter__(self):
                        out=root/'native-rotary/data/rotary';out.mkdir()
                        # Explicit opaque protocol fixture. Production numeric
                        # data comes only from the unmodified CUDA constructor.
                        payload=out/'rotary.bin';payload.write_bytes(bytes(40960*128*2))
                        receipt=dict(format='modelos-vllm8b-rotary-v1',family=FAMILY,pass_=True,
                            shape=[40960,128],dtype='BF16',configuration=CONFIGURATION,
                            producer=dict(engine='vllm',version='0.32.0',device='cuda',device_sms=170,
                                source_class=ROTARY_SOURCE_CLASS),payload=dict(file=payload.name,bytes=payload.stat().st_size))
                        (out/'rotary.json').write_text(json.dumps(receipt))
                        (root/'native-rotary/eval-boot.log').write_text('PERF_JOB_EXIT='+('0' if success else '1')+'\n')
                        return self
                    def poll(self):return None
                    def __exit__(self,*args):return False
                def launch(command,job,**kw):
                    commands.append((command,Path(job),kw));return FakeVm()
                with patch.dict(paths,gpu_lock=root/'test-only-gpu.lock'), \
                     patch.object(producer.stock,'prepare'), \
                     patch.object(producer.stock,'payload',return_value=['stock-os-payload']), \
                     patch.object(producer,'launch',side_effect=launch):
                    if success:
                        result=execute(root,config)
                        self.assertTrue(result['pass_'])
                        self.assertFalse(result['consumer_pass'])
                        self.assertFalse(result['full_native_step'])
                        self.assertEqual(result['bytes'],10485760)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'producer failed'):execute(root,config)
                self.assertEqual(len(commands),1)
                self.assertEqual(commands[0][2],dict(profile='small',lock_held=True))
                result=json.loads((root/'native-rotary/done.json').read_text())
                self.assertEqual(result['pass_'],success)
                self.assertTrue((root/'native-rotary/data/rotary/rotary.bin').is_file())
                self.assertTrue((root/'native-rotary/eval-boot.log').is_file())
                script=(root/'native-rotary/guest.sh').read_text()
                self.assertIn('model_oracle.py --rotary-engine vllm8b',script)
                self.assertNotIn('cuda-oracle',script)
                self.assertNotIn('nvcc',script)


if __name__=='__main__':unittest.main()
