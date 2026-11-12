#!/usr/bin/env python3
"""Map a captured window Program to its kernels, parameter blocks and session pointers (read-only).

For each QMD of a template of the Program family (graphs/image.json): the kernel name (program address and code
head matched against the cubin functions of a Strata capture run), the constant-bank-0 address, the kernel
parameter bytes (controls.bin at constant bank 0 + 0x380) and which u64 words point into a per-session bank.
A QMD record in graphs/programs.bin is an 8-byte header + 96 words; its constant bank 0 address is
(w[42]<<6)|((w[43]&0x7ffff)<<38) and its program address ((w[33]&0x1fffff)<<32|w[32])<<4.
Used to plan multi-slot windows (docs/proposals/flash-batch-window.md); it changes nothing.
"""
import argparse, bisect, collections, glob, json, re, struct
from pathlib import Path

PARAM_BASE = 0x380


def functions(path):
    b = Path(path).read_bytes()
    if b[:4] != b'\x7fELF':
        return []
    shoff = struct.unpack_from('<Q', b, 0x28)[0]
    shentsize, shnum, shstr = struct.unpack_from('<HHH', b, 0x3a)
    secs = [struct.unpack_from('<IIQQQQIIQQ', b, shoff+i*shentsize) for i in range(shnum)]
    names = secs[shstr][4]
    out = []
    for n, ty, fl, ad, of, sz, lk, inf, al, es in secs:
        name = b[names+n:b.index(b'\0', names+n)].decode()
        if name.startswith('.text.') and sz:
            out.append((name[6:], b[of:of+96]))
    return out


class WindowMap:
    def __init__(self, family, cubins, template, *, programs=None):
        self.family = Path(family)
        g = json.loads((self.family/'graphs/image.json').read_text())
        self.graph_bin = (self.family/'graphs/programs.bin').read_bytes()
        self.template = next(t for t in g['templates'] if t['name'] == template)
        programs = Path(programs) if programs else self.family/'programs'
        pi = json.loads((programs/'image.json').read_text())
        self.program_bin = (programs/'programs.bin').read_bytes()
        self.program_objects = [(a['va'], a['va']+a['bytes'], o['source_offset']-a.get('offset', 0))
                                for o in pi['objects'] for a in o['aliases']]
        cf = json.loads((self.family/'controls/image.json').read_text())
        offsets = {v['allocation']: v['source_offset'] for v in cf['templates'][0]['versions']}
        self.controls_bin = (self.family/'controls/controls.bin').read_bytes()
        self.control_objects = [(a['va'], a['va']+a['bytes'], offsets[o['allocation']])
                                for o in cf['objects'] for a in o['aliases']]
        data = json.loads((self.family/'data.json').read_text())
        self.banks = sorted((a['va'], a['va']+a['bytes'], k['allocation']) for k in data['banks'] for a in k['aliases'])
        self.starts = [b[0] for b in self.banks]
        self.heads = {}
        for f in glob.glob(str(Path(cubins)/'module-*.cubin')):
            for name, head in functions(f):
                self.heads.setdefault(head, set()).add(name)

    def read(self, objects, blob, va, n):
        for lo, hi, src in objects:
            if lo <= va < hi:
                return blob[src+va-lo:src+va-lo+n]

    def bank_of(self, value):
        i = bisect.bisect_right(self.starts, value)-1
        return (self.banks[i][2], value-self.banks[i][0]) if i >= 0 and value < self.banks[i][1] else None

    def qmds(self):
        t = self.template
        for i in range(t['qmds']):
            w = struct.unpack_from('<96I', self.graph_bin, t['qmd_offset']+i*t['qmd_stride']+8)
            program = ((w[33] & 0x1fffff) << 32 | w[32]) << 4
            cb0 = (w[42] << 6) | ((w[43] & 0x7ffff) << 38)
            head = self.read(self.program_objects, self.program_bin, program, 96)
            names = sorted(self.heads.get(head, ['?']))
            grid = (w[1248//32], w[1280//32] & 0xffff, w[1312//32] & 0xffff)
            yield dict(index=i, program=program, cb0=cb0, name=names[0], words=w, grid=grid)

    def params(self, qmd, n=160):
        return self.read(self.control_objects, self.controls_bin, qmd['cb0']+PARAM_BASE, n)


def short(name):
    return re.sub(r'_ZN\d+strata\d+kernels\d+_GLOBAL__N__\w+?_\d+_|_ZN\d+strata\d+', '', name)[:60]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', default='/workspaces/core/mtp-family/family')
    p.add_argument('--cubins', default='/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels')
    p.add_argument('--template', default='window-8')
    p.add_argument('--session-alloc', type=int, default=290)
    a = p.parse_args()
    m = WindowMap(a.family, a.cubins, a.template)
    session = next(b for b in m.banks if b[2] == a.session_alloc)
    rows = collections.defaultdict(lambda: [0, 0])
    for q in m.qmds():
        raw = m.params(q) or b''
        words = [struct.unpack_from('<Q', raw, k)[0] for k in range(0, len(raw)-7, 8)]
        hits = sum(1 for v in words if session[0] <= v < session[1])
        r = rows[short(q['name'])]
        r[0] += 1
        r[1] += hits
    print('%-62s %6s %9s' % ('kernel', 'qmds', 'session ptrs'))
    for k, (n, h) in sorted(rows.items(), key=lambda x: -x[1][1]):
        print('%-62s %6d %9d' % (k, n, h))
