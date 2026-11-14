"""Functional checks for canonical producer build and submission ownership."""
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kernels.capture import boot as capture
from eval import producer


class ProducerOwnership(unittest.TestCase):
    def test_prepare_owns_the_same_exclusive_kernel_lock_as_serving(self):
        with tempfile.TemporaryDirectory(dir='/workspaces') as directory:
            root=Path(directory);canonical=root/'canonical';output=root/'receipt'
            assembler=root/'ptxas';assembler.touch()
            def build(*args):
                self.assertEqual(args[0],output.resolve())
                with (canonical/'.build.lock').open('a') as rival:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(rival,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return output/'producer.json'
            with patch.dict(capture.paths,build=canonical),patch.object(capture,'build',side_effect=build):
                self.assertEqual(capture.prepare(output,root,assembler),output/'producer.json')
            self.assertFalse((output/'working').exists())

    def test_freeze_retains_one_kernel_and_rechecks_before_either_guest(self):
        with tempfile.TemporaryDirectory(dir='/workspaces') as directory:
            root=Path(directory);canonical=root/'canonical';canonical.mkdir()
            kernel=canonical/'bzImage';kernel.write_bytes(b'original producer artifact')
            receipt=canonical/'build-done.json'
            receipt.write_text(json.dumps(dict(pass_=True,mode='native-producer',generation=17,kernel=str(kernel))))
            config=dict(format='modelos-native-producer-v1',kernel=str(kernel),canonical_build=str(canonical),build_generation=17)
            storage=root/'job';storage.mkdir()
            def actual_execute(job,actual):
                self.assertEqual(actual['kernel'],str(kernel));self.assertEqual(job,storage)
                for name in [canonical.parent/(canonical.name+'.lock'),canonical/'.build.lock']:
                    with name.open('a') as rival:
                        with self.assertRaises(BlockingIOError):fcntl.flock(rival,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return dict(pass_=True)
            with patch.dict(producer.paths,build=canonical):
                frozen=producer.freeze(config,storage)
                self.assertEqual(Path(frozen['kernel']),kernel)
                self.assertFalse((storage/'producer-bzImage').exists())
                self.assertEqual(frozen['canonical_build'],str(canonical))
                with patch.object(producer,'_execute',side_effect=actual_execute) as execute:
                    self.assertTrue(producer.execute(storage,frozen)['pass_']);execute.assert_called_once()
                kernel.write_bytes(b'changed in place after queue admission')
                with patch.object(producer,'_execute') as execute,self.assertRaisesRegex(ValueError,'replaced'):
                    producer.execute(storage,frozen)
                execute.assert_not_called()
                receipt.write_text(json.dumps(dict(pass_=True,kernel=str(kernel))))
                with self.assertRaisesRegex(ValueError,'replaced'):producer.freeze(config,storage)
                with patch.object(producer,'_execute') as execute,self.assertRaisesRegex(ValueError,'canonical'):
                    producer.execute(storage,dict(format='modelos-native-producer-v1',kernel=str(kernel)))
                execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()