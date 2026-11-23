"""Explicit input-move dependencies retain their source publications."""
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from kernels.capture.offload import capture_frames
from kernels.capture.offload.link_programs import publications
from kernels.capture.recording import decode


class CaptureFrames(unittest.TestCase):
    def test_constant_zero_keeps_each_publication_instead_of_the_final_parameter_version(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            words = [0] * 96
            words[14] = 5 << 20
            words[42], words[43], words[58] = 0x1400 >> 6, 64 << 19, 1
            qmd = struct.pack('<96I', *words)
            raw = root / 'raw'
            raw.write_bytes(bytes(4096) + qmd + struct.pack('<II', 17, 29))
            index = root / 'index'
            index.write_bytes(struct.pack('<Q', 0))
            state = dict(gpu_mappings=[dict(va=0x1000, bytes=4096, memory=7, offset=0)],
                         coverage=[dict(mapping=1, index=str(index))])
            image = dict(raw=str(raw), cpu_mappings={'1': dict(cpu=0x9000, bytes=4096, memory=7)},
                         checkpoints=[dict(state, label='before'), dict(state, label='after')])
            commands = struct.pack('<II', 0x200120ad, 0x10)
            launches = [dict(seq=i+1, channel=1, work=True, entries=[dict(bytes=commands.hex())],
                writes=([dict(memory=7, offset=0, bytes=384, source=4096)] if i==0 else []) +
                       [dict(memory=7, offset=0x780, bytes=4, source=4480+i*4)]) for i in range(2)]
            transaction = dict(name='post-prefill-2', kind='post-prefill', rows=2, protocol=[],
                               before='before', after='after', setups=[], launches=launches)
            packets = capture_frames.module('parameter_test_packets',
                Path(__file__).resolve().parents[1] / 'recording/image-stream.py')
            payload = io.BytesIO()
            with patch.object(capture_frames, 'context_binding', return_value={}):
                result = capture_frames.recover(transaction, image, payload, packets, decode)
            snapshots = [p['constant_buffers'][0]['snapshot'] for p in result['publications']]
            self.assertEqual([struct.unpack_from('<I', payload.getvalue(), s['source_offset']+0x380)[0]
                              for s in snapshots], [17, 29])
            self.assertTrue(all(s['checkpoint']=='before' and s['journal_writes']>0 for s in snapshots))
            # Real dynamic launches also put arguments directly into GPU
            # CB0 through inline DMA, with no CPU store to that backing.
            final_page = bytearray(4096)
            struct.pack_into('<I', final_page, 0x780, 99)
            final_at = raw.stat().st_size
            with raw.open('ab') as stream:
                stream.write(final_page)
            after_index = root / 'after-index'
            after_index.write_bytes(struct.pack('<Q', final_at))
            image['checkpoints'][1]['coverage'] = [dict(mapping=1, index=str(after_index))]
            for i, value in enumerate((31, 0)):
                upload = struct.pack('<9I', 0x20042060, 4, 1, 0, 0x1780,
                                     0x2001206c, 0x41, 0x2001206d, value)
                launches[i]['entries'] = [dict(bytes=(upload+commands).hex())]
                launches[i]['writes'] = [dict(memory=7, offset=0, bytes=384, source=4096)] if i==0 else []
            payload = io.BytesIO()
            with patch.object(capture_frames, 'context_binding', return_value={}):
                result = capture_frames.recover(transaction, image, payload, packets, decode)
            snapshots = [p['constant_buffers'][0]['snapshot'] for p in result['publications']]
            self.assertEqual([struct.unpack_from('<I', payload.getvalue(), s['source_offset']+0x380)[0]
                              for s in snapshots], [31, 0])
            self.assertTrue(all(s['inline_writes']>0 and s['journal_writes']==0 for s in snapshots))

    def test_declared_transfer_keeps_commands_completion_and_journal_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            words = [0] * 96
            words[14] = 5 << 20
            qmd = struct.pack('<96I', *words)
            raw = root / 'raw'
            raw.write_bytes(bytes(4096) + qmd)
            index = root / 'index'
            index.write_bytes(struct.pack('<Q', 0))
            state = dict(gpu_mappings=[dict(va=0x1000, bytes=4096, memory=7, offset=0)],
                         coverage=[dict(mapping=1, index=str(index))])
            image = dict(raw=str(raw), cpu_mappings={'1': dict(cpu=0x9000, bytes=4096, memory=7)},
                         checkpoints=[dict(state, label='before'), dict(state, label='after')])
            transport = struct.pack('<II', 0x200120ad, 0x30)
            compute = struct.pack('<II', 0x200120ad, 0x10)
            completion = dict(va=0x8000, expected=2)
            launches = [dict(seq=1, channel=1, work=True, completion=completion,
                             entries=[dict(bytes=transport.hex())],
                             writes=[dict(memory=7, offset=0, bytes=384, source=4096)]),
                        dict(seq=2, channel=1, work=True, completion=completion,
                             entries=[dict(bytes=compute.hex())], writes=[])]
            transaction = dict(name='window-1', kind='window', rows=1, protocol=[],
                               before='before', after='after', setups=[], launches=launches)
            packets = capture_frames.module('frame_test_packets',
                Path(__file__).resolve().parents[1] / 'recording/image-stream.py')
            transfer = dict(publication=1, source=0x4000, destination=0x5000, bytes=64)
            with patch.object(capture_frames, 'context_binding', return_value={}):
                with self.assertRaisesRegex(ValueError, 'Unbound source command VA'):
                    capture_frames.recover(transaction, image, io.BytesIO(), packets, decode)
                payload = io.BytesIO()
                result = capture_frames.recover(transaction, image, payload, packets, decode, {1: transfer})
            shaders, external = publications(result)
            self.assertEqual([row['seq'] for row in shaders], [2])
            self.assertEqual(external[0]['caller_transfer'], transfer)
            self.assertEqual(external[0]['completion'], completion)
            self.assertTrue(external[0]['work'])
            push = external[0]['push'][0]
            self.assertEqual(payload.getvalue()[push['source_offset']:push['source_offset']+push['bytes']], transport)
            self.assertEqual(shaders[0]['qmds'], 1)
            at = shaders[0]['qmd_offset']
            self.assertEqual(payload.getvalue()[at+8:at+392], qmd)
