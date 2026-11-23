# SPDX-License-Identifier: MIT
"""A span's submissions come from the record's own sequence, not a file-order bracket.

The recorder's auxiliary bracket is thread-local, so an engine doorbell written
inside the observer's DMA window carries the auxiliary flag; the ring the store
names is what identifies the channel. A span also holds whatever slots the
engine had filled, and a slot it had not filled yet stays zero: that submission
keeps its place with no command bytes. A put that wrapped the whole ring past
the last baseline re-baselines instead of reading 7 empty slots.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from kernels.capture.offload import capture_program

EVENT = struct.Struct('<IIQQQQqII')
MAGIC = 0x31544c4d
BASE, PAGE = 0x20000, 4096
USERD, RING, COMMANDS = 0x1000, 0x2000, 0x3000   # offsets inside the one captured RAM view
HANDLE = 9


def record(kind, seq, a=0, b=0, c=0, result=0, data=b''):
    return EVENT.pack(MAGIC, kind, seq, a, b, c, result, 0, len(data)) + data


def doorbell(value):
    """The x86 MOV [memory], r13 record the engine's thread writes for a put."""
    data = bytearray(240)
    struct.pack_into('<Q', data, 32 + 13 * 8, value)   # REGISTERS[0] is r13
    data[216:219] = bytes((0x48, 0x89, 0x00))
    struct.pack_into('<I', data, 232, 1)
    return bytes(data)


def method(address, value, subchannel=1):
    return struct.pack('<I', (4 << 29) | (subchannel << 13) | (address // 4) | (value << 16))


class CaptureProgram(unittest.TestCase):
    def test_prefill_boundary_phase_is_not_a_graph_handle(self):
        from kernels.capture.offload.capture_state import SourceRecords
        from kernels.capture.recording.decode import records
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.bin'
            info = struct.pack('<8Q', 1, 32768, 1, 0, 48, 0, 34283, 0)
            path.write_bytes(record(62, 1, a=9, b=0, data=info) +
                             record(62, 2, a=9, b=1, data=info) +
                             record(54, 3, a=9, b=0x1000, c=1, data=info))
            source = SourceRecords(records)
            list(source.records(path))
            self.assertEqual([(row['phase'], row['graph']) for row in source.prefill],
                             [(0, 0), (1, 0)])
            self.assertEqual((source.windows[0]['phase'], source.windows[0]['graph']),
                             (1, 0x1000))

    def fixture(self, d):
        memory = bytearray(4 * PAGE)
        struct.pack_into('<I', memory, USERD + 0x8c, 4)                            # the ring's baseline put
        struct.pack_into('<Q', memory, RING + 4 * 8, BASE + COMMANDS | 2 << 42)    # one filled slot, one empty
        memory[COMMANDS:COMMANDS + 8] = method(0x180, 1) + method(0x184, 2)
        payload = bytes(memory)

        journal = bytearray()
        journal += record(5, 1, b=4 * PAGE, c=1)
        positions = []
        for at in range(4):
            positions.append(len(journal) + 56)
            journal += record(8, 2 + at, b=1, c=at * PAGE, data=payload[at * PAGE:(at + 1) * PAGE])
        for at, seq in ((USERD, 3), (RING, 4), (COMMANDS, 5)):
            journal += record(20, seq, data=struct.pack('<QQQIIII', BASE + at, PAGE, at, 1, 7, 1, 0))
        params = bytearray(80)
        struct.pack_into('<Q', params, 8, BASE + RING)   # the command ring
        struct.pack_into('<I', params, 16, 8)            # entries per ring wrap
        struct.pack_into('<I', params, 36, 7)            # the USERD's memory handle
        struct.pack_into('<Q', params, 72, USERD)        # the USERD's offset
        journal += record(1, 6, b=0x2b)
        journal += record(11, 6, c=1, data=bytes(params))
        journal += record(12, 6, c=0, data=struct.pack('<4I', 1, 0, HANDLE, 0xc96f) + bytes(32))
        journal += record(2, 6)
        journal += record(1, 7, b=0x2a)
        journal += record(12, 7, c=0, data=struct.pack('<4I', 1, 0, HANDLE, 0) + bytes(16))
        journal += record(12, 7, c=3, data=struct.pack('<I', 0xc36f0108))
        journal += record(12, 7, c=4, data=struct.pack('<I', 0x1425))
        journal += record(2, 7)
        journal += record(39, 8, a=1)                                     # the observer's DMA bracket
        journal += record(27, 10)
        journal += record(14, 20, a=0x800000 + USERD + 0x8c, b=1, data=doorbell(6))
        journal += record(27, 40)
        journal += record(39, 41, a=0)
        journal += record(14, 50, a=0x800000 + USERD + 0x8c, b=1, data=doorbell(3))
        journal += record(14, 60, a=0x800000 + USERD + 0x8c, b=1, data=doorbell(4))
        journal += record(27, 70)
        d.joinpath('raw.bin').write_bytes(journal)
        d.joinpath('pages1.bin').write_bytes(struct.pack('<4Q', *positions))

        allocation = bytearray(72)
        struct.pack_into('<Q', allocation, 64, PAGE)
        span = lambda label, seq: dict(label=label, seq=seq,
            allocations=[dict(memory=7, params=allocation.hex())],
            gpu_mappings=[dict(va=BASE + at, bytes=PAGE, offset=at, memory=7)
                          for at in (USERD, RING, COMMANDS)],
            coverage=[dict(mapping=1, index=str(d / 'pages1.bin'))])
        state = dict(format='modelos-strata-state-v1', raw=str(d / 'raw.bin'), host_roles=[], model_memory={},
            cpu_mappings={'1': dict(cpu=0x800000, bytes=4 * PAGE, memory=7)},
            checkpoints=[span('a', 10), span('b', 40), span('c', 70)],
            windows=[dict(seq=10, owner=0, graph=0, phase=0, info=[1, 2, 0], checkpoint='a'),
                     dict(seq=40, owner=0, graph=0, phase=1, info=[1, 2, 0], checkpoint='b'),
                     dict(seq=41, owner=0, graph=0, phase=0, info=[1, 1, 0], checkpoint='b'),
                     dict(seq=70, owner=0, graph=0, phase=1, info=[1, 1, 0], checkpoint='c')],
            mtp_transactions=[])
        path = d / 'state.json'
        path.write_text(json.dumps(state))
        return path

    def test_auxiliary_doorbell_belongs_to_the_span_its_sequence_names(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            first, second = capture_program.prepare(self.fixture(d), d / 'streams.json')['transactions']
            self.assertEqual((first['name'], [l['seq'] for l in first['launches']]), ('window-2-10', [20]))
            self.assertEqual([(l['previous'], l['put']) for l in first['launches']], [(4, 6)])
            self.assertEqual([e['address'] for e in first['launches'][0]['entries']], [BASE + COMMANDS, 0])
            self.assertEqual(first['launches'][0]['entries'][1]['bytes'], '')
            self.assertEqual(bytes.fromhex(first['launches'][0]['entries'][0]['bytes']),
                             method(0x180, 1) + method(0x184, 2))
            self.assertEqual(first['channels'][0]['handle'], HANDLE)

    def test_a_put_that_wrapped_the_ring_rebaselines_before_the_next_slot(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            second = capture_program.prepare(self.fixture(d), d / 'streams.json')['transactions'][1]
            self.assertEqual([(l['seq'], l['previous'], l['put']) for l in second['launches']], [(60, 3, 4)])
    def test_a_prefill_span_names_its_chunk_from_the_record_that_opens_it(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            path = self.fixture(d)
            state = json.loads(path.read_text())
            state['windows'] = state['windows'][:2]
            state['prefill_transactions'] = [
                dict(seq=41, owner=0, phase=0, info=[1, 4, 400, 0, 48, 0, 6, 0], checkpoint='b'),
                dict(seq=70, owner=0, phase=1, info=[1, 4, 400, 0, 48, 0, 6, 0], checkpoint='c')]
            path.write_text(json.dumps(state))
            first, prefill = capture_program.prepare(path, d / 'streams.json')['transactions']
            self.assertEqual((prefill['name'], prefill['kind'], prefill['rows']),
                             ('prefill-4-41', 'prefill', 4))
            self.assertEqual((prefill['before'], prefill['after'], prefill['begin_seq'], prefill['end_seq']),
                             ('b', 'c', 40, 70))
            # The put the ring shows at the span's start wrapped, so it only re-baselines; the next
            # submission is the chunk's first.
            self.assertEqual([(l['seq'], l['previous'], l['put']) for l in prefill['launches']], [(60, 3, 4)])

    def test_post_prefill_recovers_callback_submissions_without_relabeling_the_chunk(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            path = self.fixture(d)
            state = json.loads(path.read_text())
            state['prefill_transactions'] = state['windows'][:2]
            state['windows'] = [
                dict(seq=70, phase=0, info=[1, 1, 0], checkpoint='c'),
                dict(seq=80, phase=1, info=[1, 1, 0], checkpoint='d')]
            state['checkpoints'].append(dict(state['checkpoints'][-1], label='d', seq=80))
            path.write_text(json.dumps(state))
            post, = capture_program.prepare(path, d / 'post.json', post_prefill=True)['transactions']
            self.assertEqual((post['kind'], post['rows'], post['before'], post['after']),
                             ('post-prefill', 2, 'b', 'c'))
            self.assertEqual((post['begin_seq'], post['end_seq']), (40, 70))
            self.assertEqual([l['seq'] for l in post['launches']], [60])
            chunk, window = capture_program.prepare(path, d / 'named.json')['transactions']
            self.assertEqual((chunk['kind'], [l['seq'] for l in chunk['launches']]), ('prefill', [20]))
            self.assertEqual(window['kind'], 'window')


if __name__ == '__main__':
    unittest.main()
