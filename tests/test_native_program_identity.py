"""Host-only original-file packing; GPU instructions stay opaque."""
import io
from pathlib import Path
import tempfile
import unittest
from serve.image.native_programs import pack, module_origin
from serve.image.native_image import verify_program_payload

class NativeProgramIdentity(unittest.TestCase):
    def test_named_original_module_is_packed_once_and_aliases_keep_its_origin(self):
        source=Path('/workspaces/kernels/20261103T040556Z-compose-batch/module-203-45.cubin')
        data=source.read_bytes();origin='compose-20261103/'+source.name
        rows=[dict(role=r,entry='_small_copy_kernel',path=str(source),origin=origin) for r in ('copy_a','copy_b')]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=pack(rows,root/'pack')
            self.assertEqual((root/'pack/programs.bin').read_bytes(),data)
            for row in result['programs']:
                self.assertEqual((row['offset'],row['bytes'],row['origin']),(0,len(data),origin))
            rows[1]['origin']='other/module.cubin'
            with self.assertRaisesRegex(ValueError,'Conflicting'):pack(rows,root/'bad')
        self.assertEqual(source.read_bytes(),data)

    def test_copied_elf_header_extents_and_stream_position(self):
        source=Path('/workspaces/kernels/20261103T040556Z-compose-batch/module-203-45.cubin')
        data=source.read_bytes();row=dict(role='copy',offset=4096,bytes=len(data),origin='compose/'+source.name)
        stream=io.BytesIO(bytes(4096)+data);stream.seek(29)
        verify_program_payload(stream,[row,dict(row,role='alias')],len(stream.getvalue()))
        self.assertEqual(stream.tell(),29)
        stream.seek(4096);stream.write(b'BAD!');stream.seek(29)
        with self.assertRaisesRegex(ValueError,'not ELF'):verify_program_payload(stream,[row],len(stream.getvalue()))
        self.assertEqual(stream.tell(),29)
        with self.assertRaisesRegex(ValueError,'Truncated'):verify_program_payload(io.BytesIO(bytes(4096)),[row],4096+len(data))
        with self.assertRaisesRegex(ValueError,'extent'):verify_program_payload(io.BytesIO(data),[row],len(data))

    def test_legacy_absence_and_invalid_origin(self):
        self.assertIsNone(module_origin({}))
        self.assertEqual(module_origin(dict(origin='vllm032-r8/module-326-71.cubin')),'vllm032-r8/module-326-71.cubin')
        for origin in ('','a\0b','a b','a'*513,5,['module']):
            with self.subTest(origin=origin),self.assertRaisesRegex(ValueError,'origin'):module_origin(dict(origin=origin))

if __name__=='__main__':unittest.main()
