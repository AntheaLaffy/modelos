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

    def test_freeze_holds_shared_kernel_lock_and_refuses_an_intervening_rebuild(self):
        with tempfile.TemporaryDirectory(dir='/workspaces') as directory:
            root=Path(directory);canonical=root/'canonical';canonical.mkdir()
            kernel=canonical/'bzImage';kernel.write_bytes(b'original producer artifact')
            receipt=canonical/'build-done.json'
            receipt.write_text(json.dumps(dict(pass_=False,mode='native-producer',generation=17,kernel=str(kernel))))
            config=dict(format='modelos-native-producer-v1',kernel=str(kernel),canonical_build=str(canonical),build_generation=17)
            storage=root/'job';storage.mkdir()
            original_copy=producer.shutil.copyfile
            def copy(*args):
                with (canonical/'.build.lock').open('a') as rival:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(rival,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return original_copy(*args)
            with patch.dict(producer.paths,build=canonical),patch.object(producer.shutil,'copyfile',side_effect=copy):
                frozen=producer.freeze(config,storage)
            self.assertEqual(Path(frozen['kernel']).read_bytes(),kernel.read_bytes())
            self.assertNotIn('canonical_build',frozen)
            receipt.write_text(json.dumps(dict(pass_=True,kernel=str(kernel))))
            later=root/'later';later.mkdir()
            with patch.dict(producer.paths,build=canonical),self.assertRaisesRegex(ValueError,'replaced'):
                producer.freeze(config,later)
            self.assertFalse((later/'producer-bzImage').exists())


if __name__ == '__main__':
    unittest.main()