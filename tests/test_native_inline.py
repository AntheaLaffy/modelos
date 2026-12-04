"""Generic native-directory readonly RAW inputs, using inert host records."""
import json
import struct
from eval.bench.inputs import provision
from tools.arch import publish
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from tests import test_native_rebind
from kernels.capture.image import native_descriptor

class NativeInline(unittest.TestCase):
    def test_raw_view_keeps_bank_extent_and_adds_only_declared_directory_bytes(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(publish.paths,gpu_lock=Path(temp)/'gpu.lock'):
            root=Path(temp);old,_,_,_=test_native_rebind.NativeRebindWriter().fixture(root)
            old['runtime_descriptor']['format']='modelos-native-descriptor-v1'
            (root/'image.json').write_text(json.dumps(old));disk=root/'image.bin'
            inode=disk.stat().st_ino;tail=old['runtime_descriptor']['offset'];before=disk.read_bytes()
            with disk.open('r+b') as stream:
                stream.seek(8);stream.write(struct.pack('<I',3))
            configs=[('rq1-count-2-modelos',dict(native_models=[dict(directory=str(root))]))]
            self.assertEqual(provision(root,configs,root),[])
            self.assertEqual(struct.unpack_from('<I',disk.read_bytes(),8)[0],3)
            self.assertEqual(provision(root,configs,root,fetch=True),[])
            modified=disk.stat().st_mtime_ns
            self.assertEqual(provision(root,configs,root,fetch=True),[])
            self.assertEqual(disk.stat().st_mtime_ns,modified)
            new=json.loads((root/'image.json').read_text())
            self.assertEqual(struct.unpack_from('<I',disk.read_bytes(),8)[0],2)
            self.assertEqual(new['runtime_descriptor']['format'],'modelos-image-directory-v11')
            programs=new['layout']['programs'];programs.extend([dict(programs[0],role='assertfail'),dict(programs[0],role='second')])
            raw=native_descriptor.encode(new);fields=dict(zip(native_descriptor.FIELDS,native_descriptor.HEADER.unpack_from(raw)[5:]))
            self.assertEqual([native_descriptor.PROGRAM.unpack_from(raw,fields['programs']+i*native_descriptor.PROGRAM.size)[-2]
                              for i in range(3)],[0,0xffffffff,1])
            data=b'HOST RECORD';new=publish.publish(root,root,{'modelos.arch':data})
            self.assertEqual(bytes.fromhex(new['layout']['tensors'][-1]['inline_bytes']),data)
            self.assertEqual(disk.read_bytes()[4096:tail],before[4096:tail]);self.assertEqual(disk.stat().st_ino,inode)
            with disk.open('rb') as stream:native_descriptor.read_published(new,stream)

    def test_arithmetic_or_truncated_inline_view_is_not_a_raw_metadata_input(self):
        with tempfile.TemporaryDirectory() as temp:
            m,_,_,_=test_native_rebind.NativeRebindWriter().fixture(Path(temp));m['layout']['tensors'][0]['inline_bytes']='00'*4096
            with self.assertRaises(ValueError):native_descriptor.encode(m)
            m['layout']['tensors'][0]['dtype']='RAW';m['layout']['tensors'][0]['inline_bytes']='00'
            with self.assertRaises(ValueError):native_descriptor.encode(m)

if __name__=='__main__':unittest.main()
