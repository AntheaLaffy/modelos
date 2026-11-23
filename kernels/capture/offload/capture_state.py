"""Index a source-engine recording without copying its model banks.

The shared page compiler retains raw payload offsets. File-backed pages retain
file identity and offset; their legacy observation tag is opaque and unused.
Repeated checkpoint labels are named by their recorded sequence. Architecture
annotations remain data for Program producers, never inferred launch inputs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.source_layout import decode as q8_layout

FILE_REFERENCE = 1 << 63


class SourceRecords:
    def __init__(self, records):
        self.source = records
        self.files = {}
        self.roles = []
        self.graphs = []
        self.tiers = []
        self.windows = []
        self.plans = []
        self.contexts = []
        self.commits = []
        self.mtp = []
        self.prefill = []
        self.q8 = []
        self.memory = {}
        self.snapshots = {}
        self.active = None
        self.pending = None

    @staticmethod
    def words(record):
        data = record['data']
        if len(data) % 8:
            raise ValueError('Truncated source annotation')
        return list(struct.unpack('<%dQ' % (len(data) // 8), data))

    def records(self, path):
        for record in self.source(path):
            kind = record['kind']
            if kind == 46:
                self.files[record['a']] = dict(path=record['data'].decode(), bytes=record['b'])
            elif kind in (47, 48):
                if len(record['data']) != 16 or record['result'] not in self.files:
                    raise ValueError('Unbound source file page')
                offset = struct.unpack_from('<Q', record['data'])[0]
                if offset > self.files[record['result']]['bytes'] - 4096 or record['c'] % 4096:
                    raise ValueError('File page exceeds source extent')
                record = dict(record, kind=8, payload=FILE_REFERENCE | record['payload'])
            elif kind == 49:
                self.roles.append(dict(seq=record['seq'], cpu=record['a'], bytes=record['b'],
                                       role=record['c'], name=record['data'].decode()))
            elif kind == 50:
                words = self.words(record)
                header, count = record['c'], record['b']
                if len(words) != header + count * 3:
                    raise ValueError('Truncated tier annotation')
                self.tiers.append(dict(seq=record['seq'], layer=record['a'], shape=words[:header],
                    experts=[dict(ram=words[header+3*i], gpu=words[header+3*i+1],
                        slot=struct.unpack('<q', struct.pack('<Q', words[header+3*i+2]))[0])
                        for i in range(count)]))
            elif kind in (54, 59, 60, 62):
                row = dict(seq=record['seq'], owner=record['a'],
                           graph=0 if kind == 62 else record['b'],
                           phase=record['b'] if kind == 62 else record['c'], info=self.words(record))
                (self.windows if kind == 54 else self.commits if kind == 59
                 else self.mtp if kind == 60 else self.prefill).append(row)
                self.pending = row
            elif kind == 55:
                self.plans.append(dict(seq=record['seq'], layer=record['a'], tokens=record['b'],
                    top=record['c'], step=record['result'], info=self.words(record)))
            elif kind == 56:
                self.contexts.append(dict(seq=record['seq'], owner=record['a'], info=self.words(record)))
            elif kind == 61:
                row = q8_layout(record['data'])
                if record['b'] != len(record['data']) or record['c'] != 0:
                    raise ValueError('Source Q8 observation header differs from payload')
                self.q8.append(dict(seq=record['seq'], owner=record['a'], **row))
            elif kind == 57:
                key = (record['c'], record['a'])
                if record['result']:
                    self.memory[key] = dict(seq=record['seq'], host=record['c'],
                                           address=record['a'], bytes=record['b'])
                else:
                    self.memory.pop(key, None)
            elif kind == 44 or kind == 43 and len(record['data']) != 4096:
                self.graphs.append(dict(kind=kind, seq=record['seq'], graph=record['a'],
                    key_a=record['b'], key_b=record['c'], payload=record['payload'], bytes=len(record['data'])))
                continue
            elif kind == 42 and len(record['data']) != 8:
                continue
            if kind == 7:
                self.active = record['data'].decode() + '-' + str(record['seq'])
                record = dict(record, data=self.active.encode())
                if self.pending is not None:
                    self.pending['checkpoint'] = self.active
                    self.pending = None
            elif kind == 27:
                if self.active is None:
                    raise ValueError('Checkpoint end without beginning')
                record = dict(record, data=self.active.encode())
                self.snapshots[self.active] = list(self.memory.values())
            yield record


def prepare(recording, output):
    recording, output = Path(recording), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('capture_pages',
        Path(__file__).resolve().parents[3] / 'kernels/capture/recording/image-state.py')
    compiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compiler)
    source = SourceRecords(compiler.records)
    image = compiler.compile_state(output, raw=recording, record_source=source.records)
    image.update(format='modelos-strata-state-v1', file_reference_tag=FILE_REFERENCE,
        files=source.files, host_roles=source.roles, production_graphs=source.graphs,
        tier_maps=source.tiers, windows=source.windows, plan_bindings=source.plans,
        window_contexts=source.contexts, window_commits=source.commits,
        mtp_transactions=source.mtp, prefill_transactions=source.prefill,
        model_memory=source.snapshots, q8_layouts=source.q8,
        boundary='Page indices into the retained source recording and immutable file extents; '
                 'no model-bank copy, digest, launch, GPU arithmetic or serving result')
    (output / 'image.json').write_text(json.dumps(image, indent=2) + '\n')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.recording, args.output)
    print(json.dumps(dict(checkpoints=len(result['checkpoints']),
        windows=len(result['windows']), mtp_transactions=len(result['mtp_transactions']),
        files=len(result['files']), gaps=result['gaps'], boundary=result['boundary'])))


if __name__ == '__main__':
    main()
