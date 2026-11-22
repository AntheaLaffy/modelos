"""Assemble Programs, controls and initialized model data from ONE capture.

All operands already name that capture's actual allocations and indexed bytes.
Another recording's allocation order is never an address-placement contract.
"""
import argparse
import bisect
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

# The repository root goes first: `capture_frames` imports `kernels.capture.recording`
# at load time, so inserting the root after it is one import too late.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernels.capture.offload.capture_frames import Checkpoint  # noqa: E402
from kernels.capture.image.metadata import source_arguments

KINDS = {'window': 'window', 'mtp-prefill': 'draft-prompt', 'mtp-draft': 'draft', 'prefill': 'prefill'}


def final_mappings(state):
    return [c for c in state['checkpoints'] if c['label'].startswith('strata-done')][-1]['gpu_mappings']


def link(source, target):
    os.link(source, target)


def context(streams, mappings):
    """Context-share bindings from the capture's maintenance publications."""
    state = {}
    for p in sorted(streams['transactions'][0]['setups'], key=lambda p: p['seq']):
        for entry in p['entries']:
            block = bytes.fromhex(entry['bytes'])
            words = struct.unpack('<%dI' % (len(block) // 4), block)
            at = 0
            while at < len(words):
                h = words[at]
                op, sub, method, n = h >> 29, (h >> 13) & 7, (h & 0x1fff) * 4, (h >> 16) & 0x1fff
                if not h:
                    at += 1
                    continue
                if op == 4:
                    pairs = [(method, n)]
                else:
                    pairs = [(method + 4 * (i if op == 1 else min(i, 1) if op == 5 else 0), v)
                             for i, v in enumerate(words[at + 1:at + 1 + n])]
                for m, v in pairs:
                    if sub == 1:
                        state[m] = v
                at += 1 if op == 4 else n + 1

    def size(hi, lo):
        address = state[hi] << 32 | state[lo]
        return next(m['bytes'] for m in mappings if m['va'] == address and not m['offset'])
    return dict(local_window=state[0x7b0] << 32 | state[0x7b4], shared_window=state[0x2a0] << 32 | state[0x2a4],
                local_bytes=size(0x790, 0x794), valid_bytes=state[0x208], pool_bytes=size(0x1574, 0x1578),
                local_size_hi=state[0x2e4], local_size_lo=state[0x2e8], local_count=state[0x2ec],
                qmd_version=state[0x288], spa_version=state[0x310], texture_version=state[0x7ac],
                header_limit=state[0x157c], sampler_limit=state[0x1564])


def controls(state, programs, output, source_run, source_pack, forbidden=()):
    """Materialize actual Program constant-buffer controls, one implementation."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    mappings = final_mappings(state)
    final = next(c for c in reversed(state['checkpoints']) if c['label'].startswith('strata-done'))['label']
    run, pack = str(source_run), str(source_pack)
    producer = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                       'rev-parse', 'HEAD'], text=True).strip()
    def inside(va, ranges):
        return any(a <= va < a + n for a, n in ranges)
    controls, buffers, in_bank = {}, {}, 0
    for p in programs['programs']:
        for pub in p['publications']:
            for cb in pub['constant_buffers']:
                m = next(m for m in mappings if m['va'] <= cb['va'] < m['va'] + m['bytes'])
                if inside(cb['va'], forbidden):
                    # capture_banks already copies the whole allocation, so this buffer's bytes are the
                    # bank's: a second copy under a second allocation would be the same bytes twice.
                    # A prefill capture's parameter blocks live in its program banks (1,200 such buffers
                    # in r7), and capture_banks records their version mismatches as numbers.
                    in_bank += 1
                    continue
                controls[m['va']] = m
                buffers[(cb['slot'], cb['va'])] = dict(cb=cb['slot'], allocation=m['memory'],
                                                       offset=cb['va'] - m['va'], bytes=cb['bytes'], va=cb['va'])
    selected = next(c for c in state['checkpoints'] if c['label'] == final)
    allocations = {a['memory']: a for a in selected['allocations']}

    def vidmem(memory):
        # NVOS32 attr bits 26:25: 0 is video memory. Imported host memory has no allocation record.
        a = allocations.get(memory)
        return int(a is not None and len(a['params']) >= 64 and not (int.from_bytes(bytes.fromhex(a['params'])[24:28], 'little') >> 25) & 3)
    objects, versions, cursor = [], [], 0
    with Checkpoint(state, final) as cp, (out / 'controls.bin').open('wb') as payload:
        for va in sorted(controls):
            m = controls[va]
            payload.write(cp.gpu(va, m['bytes']))
            objects.append(dict(allocation=m['memory'], bytes=m['bytes'], kind='driver-control', tier=vidmem(m['memory']),
                                aliases=[dict(va=va, offset=0, bytes=m['bytes'])]))
            versions.append(dict(allocation=m['memory'], source_offset=cursor, bytes=m['bytes']))
            cursor += m['bytes']
    result = dict(
        format='modelos-strata-driver-control-objects-v1', producer_commit=producer, source_run=run, source_pack=pack,
        payload='controls.bin', payload_bytes=cursor, objects=objects,
        templates=[dict(name='programs', checkpoint=final, constant_buffers=sorted(buffers.values(), key=lambda b: (b['va'], b['cb'])),
                        versions=versions)],
        constant_buffers_in_program_banks=in_bank,
        boundary='Driver control mappings at the capture\'s final checkpoint: every Program parameter block '
                 'is written by then and none changes afterwards')
    (out / 'image.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def prepare(args):
    out = Path(args.output)
    state_path=Path(args.state).resolve()
    state=json.loads(state_path.read_text())
    run=str(Path(args.run).resolve())
    data=json.loads(Path(args.data).read_text())
    live=json.loads(Path(args.live).read_text())
    for name,source in (("model data",data),("live ports",live)):
        if (Path(source.get('source_state','')).resolve()!=state_path or
            Path(source.get('source_run','')).resolve()!=Path(run)):
            raise ValueError(name+" must come from the same exact source capture")
    mappings=final_mappings(state)
    run_args=source_arguments(run)
    if data.get('source_args',run_args)!=run_args:
        raise ValueError("Changed source run arguments")
    min_p=float(run_args[run_args.index('--spec-min-p')+1]) if '--spec-min-p' in run_args else 0.0
    producer=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[3]),
                                     'rev-parse','HEAD'],text=True).strip()
    pack=data['source_pack']
    data_aliases=[(a['va'],a['bytes']) for b in data['banks'] for a in b['aliases']]
    for name,path in (("streams",Path(args.streams)),("programs",Path(args.programs)/'image.json'),
                      ("banks",Path(args.banks)/'image.json')):
        source=json.loads(path.read_text())
        if Path(source.get('source_state','')).resolve()!=state_path:
            raise ValueError(name+" must come from the same exact source capture")
    out.mkdir(parents=True,exist_ok=False)
    for d in ('graphs','programs'):(out/d).mkdir()
    live.update(source_run=run,graphs=str((out/'graphs').resolve()))
    (out/'live.json').write_text(json.dumps(live,indent=1)+'\n')

    # Program banks of this capture.
    banks = json.loads((Path(args.banks) / 'image.json').read_text())
    banks.update(source_run=run, source_pack=pack)
    link(Path(args.banks) / banks['payload'], out / 'programs' / 'programs.bin')
    (out / 'programs' / 'image.json').write_text(json.dumps(banks, indent=1) + '\n')
    bank_aliases = [(a['va'], a['bytes']) for o in banks['objects'] for a in o['aliases']]

    # The same source control decoder is also used before model-data packing.
    programs = json.loads((Path(args.programs) / 'image.json').read_text())
    control_report = controls(state, programs, out / 'controls', run, pack, data_aliases + bank_aliases)

    # Templates: the linked Programs with their MODEL counters.
    templates, draft = [], None
    for p in programs['programs']:
        kind = KINDS[p['kind']]
        publications = []
        for pub in p['publications']:
            # The publication's own MODEL fence address, not the whole observation row: the Image keeps one
            # fence record per address and one index per publication.
            changed = [o['va'] for o in pub['counter_observations'] if o['changed']]
            publications.append(dict(seq=pub['seq'], channel=pub['channel'], work=pub['work'],
                                     completion=pub['completion'], push=pub['push'], fence=changed[0] if changed else None))
        fences = [dict(va=o['va'], width=o['width'], value=o['value'])
                  for pub in p['publications'] for o in pub['counter_observations'] if o['changed']]
        templates.append(dict(name='%s-%d' % (p['kind'], p['rows']), kind=kind, rows=p['rows'],
                              source=p['name'], qmd_offset=p['qmd_offset'], qmd_stride=p['qmd_stride'],
                              qmds=p['qmds'], publications=publications, model_fences=fences))
        if kind in ('draft-prompt', 'draft'):
            info = p['protocol']
            head = dict(max_rows=info[3], heads=info[7], tokens=info[8], steps=info[9], positions=info[10],
                        row=info[11], drafts=info[12], probabilities=info[13], window=info[15], input=info[16],
                        hc=info[19], embedding=info[20], max_drafts=info[21], context=info[22], min_p=min_p)
            # Each port's extent is the engine's own host allocation for it.
            head['bytes'] = {port: next(r['bytes'] for r in state['host_roles'] if r['cpu'] == head[port])
                             for port in ('tokens', 'steps', 'positions', 'row', 'drafts', 'probabilities')}
            if draft is not None and draft != head:
                raise ValueError('Draft Programs disagree on their draft head')
            draft = head
    link(Path(args.programs) / programs['payload'], out / 'graphs' / 'programs.bin')
    streams = json.loads(Path(args.streams).read_text())
    graphs = dict(format='modelos-strata-program-templates-v1', source_run=run, source_pack=pack,
                  producer_commit=producer, source_programs=str(Path(args.programs).resolve()),
                  payload='programs.bin', payload_bytes=programs['payload_bytes'],
                  context=context(streams, mappings), draft_head=draft, templates=templates,
                  boundary='Linked Program publication versions of one capture; GPU execution, acceptance and '
                           'serving are measured by the Flash run')
    (out / 'graphs' / 'image.json').write_text(json.dumps(graphs, indent=1) + '\n')
    (out / 'data.json').write_text(json.dumps(data) + '\n')

    # Report what the Programs' parameter blocks point at that no Image view maps.
    def finder(ranges):
        ranges = sorted(ranges)
        starts = [a for a, n in ranges]

        def find(v):
            at = bisect.bisect_right(starts, v) - 1
            return ranges[at] if at >= 0 and v < ranges[at][0] + ranges[at][1] else None
        return find
    control_objects = control_report['objects']
    final = control_report['templates'][0]['checkpoint']
    control_aliases = [a for obj in control_objects for a in obj['aliases']]
    covered = finder(data_aliases + bank_aliases + [(a['va'], a['bytes']) for a in control_aliases])
    mapped = finder([(m['va'], m['bytes']) for m in mappings])
    unbound = {}
    with Checkpoint(state, final) as cp:
        for b in control_report['templates'][0]['constant_buffers']:
            block = cp.gpu(b['va'], b['bytes'])
            for at in range(0, len(block) - 7, 8):
                v = struct.unpack_from('<Q', block, at)[0]
                m = mapped(v)
                if m is not None and covered(v) is None:
                    unbound[m[0]] = dict(va=m[0], bytes=m[1])
    return dict(templates=[(t['name'], len(t['publications']), t['qmds']) for t in templates],
                controls=len(control_objects), control_bytes=control_report['payload_bytes'], unbound=sorted(unbound.values(), key=lambda m: m['va']),
                context=graphs['context'], draft_head=draft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('state', 'streams', 'programs', 'banks', 'data', 'live', 'run', 'output'):
        parser.add_argument('--' + name, required=True)
    print(json.dumps(prepare(parser.parse_args())))


if __name__ == '__main__':
    main()
