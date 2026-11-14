"""Selected-base publication replaces metadata and preserves raw recordings."""
import json
from pathlib import Path
import tempfile
import unittest

from serve.image.native_boot import promote

class NativeBootPromotion(unittest.TestCase):
    def test_existing_base_and_raw_survive_success_and_rejected_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);producer=root/'producer';producer.mkdir()
            output=root/'selected';output.mkdir()
            raw=output/'tape-old.bin';raw.write_bytes(b'retained raw recording')
            captures=[]
            for i in range(2):
                p=producer/f'tape-{i}.bin';p.write_bytes(bytes([i])*16)
                captures.append(dict(tape=str(p),dropped=0,exhaustions=0))
            context=dict(version=2,copy_class=0xcab5,token=0x40000002)
            receipt=dict(pass_=True,captures=captures,plan=dict(native_context=context))
            source=producer/'done.json';source.write_text(json.dumps(receipt))
            (output/'bootstrap.json').write_text('{"previous":true}')
            path=promote(producer,output);metadata=json.loads(path.read_text())
            self.assertEqual(metadata['plan']['native_context'],context)
            self.assertEqual(metadata['captures'][1]['path'],str((producer/'tape-1.bin').resolve()))
            self.assertEqual(raw.read_bytes(),b'retained raw recording')
            before=path.read_bytes();receipt['captures'][0]['dropped']=1
            source.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'Incomplete'):promote(producer,output)
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(raw.read_bytes(),b'retained raw recording')
            self.assertFalse((output/'bootstrap.json.next').exists())

if __name__=='__main__':unittest.main()