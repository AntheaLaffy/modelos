#!/usr/bin/env python3
"""Build the slot-group window template (window-8 with one row per slot) from the captured window-8 Program.

Part 1 (this file today): the plan in memory + invariant checks; nothing is written. A plan is the new QMD list
(records with new VAs, chain links, patched parameter blocks) plus the pushbuffer root remap.

  slot s (0..SLOTS-1) = window row s; rows SLOTS..7 are padding (never committed).
  session pointers of slot s: alloc 290 bank + DELTA[s]; padding PLE rows use the spare session (alloc 294).
Recipes: kernels/capture/offload/batch_window.py (RECIPES). Kinds: clone = SLOTS patched copies spliced where the original was;
perrow = the original in place with its row's slot history; group = in place with a GdnGroups table.
"""
import argparse, struct, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_map import WindowMap, short, PARAM_BASE
import batch_window as bw

SLOTS = 4
DELTA = {0: 0, 1: -0x10000000, 2: -0x20000000, 3: -0x30000000, 'pad': -0x40000000}
# Layer 0's indexer tail snapshot is the x word of the first idx_snap launch (1536 B = the whole tail, 3 rows of
# 512 B; layers 1536 B apart). Its absolute VA belongs to one capture (0x7ef6ddfb7a00 in the 20261105 one,
# 0x7f3041fb7a00 in the 20261118 one), so it is read from the launch that names it, not written down.
SNAP0_FALLBACK = 0x7ef6ddfb7a00
SNAP_OFF = 0x1000
SNAP0 = SNAP0_FALLBACK   # rebound per capture by plan()
SNAP_LAYERS = 16
PORTS_BASE = None         # GPU address of io.commit (H2D-fed each window from the CPU role)
PORTS_ROLE_OFFSET = 64
PORT_STRIDE = 64          # per slot: keep (+0), index (+4), positions (+8..+40)
CHAIN_FLAGS = 19          # bits 336..340 of a chained QMD whose dependency is the previous kernel's completion


def bits_get(w, hi, lo):
    v = 0
    for b in range(lo, hi+1):
        v |= ((w[b//32] >> (b % 32)) & 1) << (b-lo)
    return v


def bits_set(w, hi, lo, value):
    for b in range(lo, hi+1):
        bit = (value >> (b-lo)) & 1
        w[b//32] = (w[b//32] & ~(1 << (b % 32))) | (bit << (b % 32))


def get_q(p, off): return struct.unpack_from('<Q', p, off)[0]
def put_q(p, off, v): struct.pack_into('<Q', p, off, v & (2**64-1))
def put_i(p, off, v): struct.pack_into('<i', p, off, v)


class Rec:
    def __init__(self, va, words, region, name):
        self.va, self.words, self.region, self.name = va, list(words), region, name
        self.orig = list(words)
        self.params = None        # bytearray of the cb0 region when patched
        self.origin = None
        self.next_old = None      # old VA of the successor (from word 12)


def load(m):
    cf = m.cf
    regions = {(b['cb'], b['va']): b for b in cf['templates'][0]['constant_buffers']}
    t = m.template
    recs = []
    for q in m.qmds():
        w = q['words']
        va = struct.unpack_from('<Q', m.graph_bin, t['qmd_offset']+q['index']*t['qmd_stride'])[0]
        region = regions.get((0, q['cb0']))
        r = Rec(va, w, region, short(q['name']))
        r.full_name = q['name']
        r.index = q['index']
        r.next_old = (w[12] << 8) if w[12] else None
        recs.append(r)
    return recs


def region_bytes(m, region):
    return bytearray(m.read(m.control_objects, m.controls_bin, region['va'], region['bytes']))


def patch(rec, key, recipe, slot, m, ports_va, row=None):
    """Return the patched parameter bytes for `slot` (the clone's own copy of the region)."""
    p = region_bytes(m, rec.region)
    delta = DELTA[slot] if slot in DELTA else DELTA['pad']
    for item in recipe['words']:
        kind, i = item[0], item[1]
        off = PARAM_BASE + 8*i
        if kind == 's':
            put_q(p, off, get_q(p, off) + delta)
        elif kind == 'r':
            put_q(p, off, get_q(p, off) + slot*item[2])      # one row per slot: first = slot
        elif kind == 't':
            # slot 0 keeps the window's snapshot; slot s>=1 gets its own 1536 B per layer in the control object
            if slot != 0:
                o = get_q(p, off)
                assert (o - SNAP0) % 1536 == 0 and 0 <= (o - SNAP0)//1536 < SNAP_LAYERS, hex(o)
                put_q(p, off, ports_va + SNAP_OFF + ((slot-1)*SNAP_LAYERS + (o - SNAP0)//1536)*1536)
        elif kind == 'k':
            # the window's own H2D-fed commit port io.commit = {n_keep, n_keep-1, positions[8]}: every slot keeps one token (keep and
            # index are shared words), slot s's position is positions[s] (the CPU fills positions[0..3] with the rows' positions)
            put_q(p, off, PORTS_BASE + (item[2] if item[2] < 8 else 8 + 4*slot))
    for item in recipe.get('counts', []):
        _, i, shift, _ = item
        off = PARAM_BASE + 8*i
        v = get_q(p, off)
        v = (v & ~(0xffffffff << shift)) | (1 << shift)
        put_q(p, off, v)
    return p


def gdn_group_table(p, rec, base_state, nslots):
    """GdnGroups after the xq word (param word 14): state[8], keep[8], first[8], ntok[8], n."""
    off = PARAM_BASE + 8*14
    for i in range(nslots):
        put_q(p, off + 8*i, base_state + DELTA[i])
        put_q(p, off + 64 + 8*i, 0)
        put_i(p, off + 128 + 4*i, i)
        put_i(p, off + 160 + 4*i, 1)
    put_i(p, off + 192, nslots)


def snap0(m, recs):
    """Layer 0's indexer tail snapshot VA, from the first launch that takes it (n == 96)."""
    for r in recs:
        if 'q36_engine' not in r.full_name or not r.region:
            continue
        p = bytes(region_bytes(m, r.region))
        if struct.unpack_from('<q', p, PARAM_BASE + 16)[0] != 96:
            continue
        return struct.unpack_from('<Q', p, PARAM_BASE)[0]
    return SNAP0_FALLBACK


def plan(m, ports_va, only=None, noparams=False):
    global SNAP0
    recs = load(m)
    SNAP0 = snap0(m, recs)
    session = bw.session_bank(m.banks, [
        bytes(region_bytes(m, r.region))[PARAM_BASE:PARAM_BASE+2048]
        for r in recs if r.region])
    out, expansions = [], {}
    perrow = collections.Counter()
    base_state = None
    for r in recs:
        raw = m.params_by_region(r) if hasattr(m, 'params_by_region') else None
    for r in recs:
        name = r.name
        params = bytes(region_bytes(m, r.region)) if r.region else b''
        pw = params[PARAM_BASE:PARAM_BASE+2048]
        hits = bw.session_words(pw, session)
        key = None
        if hits:
            key = next((k for k in sorted(bw.RECIPES, key=len, reverse=True) if k in name), None)
            if key is None and 'q36_engine' in r.full_name and len(pw) >= 24:
                n = struct.unpack_from('<q', pw, 16)[0]
                key = 'k_gate_mul/ple_snap' if n == 23040 else ('k_gate_mul/idx_snap' if n == 96 else None)
            if key is None:
                raise ValueError('no recipe for qmd %d %s' % (r.index, name))
            if only is not None and key not in only:
                key = None          # bisecting: this kernel keeps its original launch
        if key is None:
            expansions[r.index] = [r]
            continue
        recipe = bw.RECIPES[key]
        mode = recipe['mode']
        new = []
        if mode == 'clone':
            for s in range(SLOTS):
                c = Rec(0, r.words, r.region, name); c.full_name = r.full_name; c.index = r.index
                c.params = None if noparams else patch(r, key, recipe, s, m, ports_va)
                c.next_old = r.next_old; c.slot = s; c.key = key
                if recipe.get('grid') and not noparams:
                    axis, kind = recipe['grid']
                    gw = [(1279, 1248), (1295, 1280), (1327, 1312)][axis]
                    bits_set(c.words, gw[0], gw[1], 2 if kind == '2n' else 1)
                if key == 'block_scores_multi' or key == 'append':
                    pass
                new.append(c)
        elif mode == 'perrow':
            row = perrow[key]; perrow[key] += 1
            slot = row if row < SLOTS else 'pad'
            c = Rec(0, r.words, r.region, name); c.full_name = r.full_name; c.index = r.index
            c.params = patch(r, key, recipe, slot, m, ports_va) if slot != 'pad' else patch(r, key, recipe, 'pad', m, ports_va)
            c.next_old = r.next_old; c.slot = slot; c.key = key
            new.append(c)
        elif mode == 'group':
            c = Rec(0, r.words, r.region, name); c.full_name = r.full_name; c.index = r.index
            p = bytearray(params)
            gdn_group_table(p, r, get_q(p, PARAM_BASE), SLOTS)
            c.params = p; c.next_old = r.next_old; c.slot = 'group'; c.key = key
            bits_set(c.words, 1295, 1280, SLOTS)
            new.append(c)
        expansions[r.index] = new
    return recs, expansions


def assemble(m, recs, exp):
    """New QMD list with VAs 0x200*(k+1), links remapped through first/last of every expansion, pushes patched."""
    order = []
    first, last = {}, {}
    for r in recs:
        for c in exp[r.index]:
            order.append(c)
        first[r.va] = exp[r.index][0]
        last[r.va] = exp[r.index][-1]
    for k, c in enumerate(order):
        c.new_va = 0x200*(k+1)
    byold = {r.va: r.index for r in recs}
    for r in recs:
        chain = exp[r.index]
        orig = r.orig
        for j, c in enumerate(chain):
            c.words = list(c.words)   # keeps the plan's grid edits (resetting to orig dropped them: every clone kept 8 rows)
            if j > 0:
                # a clone after the first has ONE parent (the previous clone): the parent count of a join QMD
                # (words 4 low bits and 6, = its in-degree) and the single-parent flag (word 0 bit 31) must not be inherited
                c.words[0] |= 0x80000000
                c.words[4] &= ~3
                c.words[6] = 0
            if c is not chain[-1]:
                nxt = chain[j+1]
                # the plain chain link: bit 3 (0x8) of this field marks a producer of a JOIN target (counted parents),
                # which a clone's successor (the next clone, single parent) is not
                bits_set(c.words, 351, 336, 0x4033)
                c.words[12] = nxt.new_va >> 8
                c.words[13] = 0
                if not orig[12]:                        # a chain end's clone before the last: no release, chained
                    bits_set(c.words, 291, 288, 0)
                    c.words[9] = 0
                    c.words[10] &= 0xffff0000
            else:
                for w in (12, 13):
                    old = orig[w] << 8
                    if old:
                        c.words[w] = first[old].new_va >> 8
    return order, first, last


def check(m, recs, exp, order, first, last):
    problems = []
    vas = {c.new_va for c in order}
    for c in order:
        for w in (12, 13):
            v = c.words[w] << 8
            if v and v not in vas:
                problems.append('dangling link word %d of %s' % (w, c.name))
    # edge multiset: original (j -> i) == (last(E(j)) -> first(E(i))) for every original link
    orig_edges = collections.Counter()
    for r in recs:
        for w in (12, 13):
            if r.orig[w]:
                orig_edges[(r.va, r.orig[w] << 8)] += 1
    new_edges = collections.Counter()
    for c in order:
        for w in (12, 13):
            if c.words[w]:
                new_edges[(c.new_va, c.words[w] << 8)] += 1
    expected = collections.Counter()
    for (a, b), n in orig_edges.items():
        expected[(last[a].new_va, first[b].new_va)] += n
    internal = sum(1 for r in recs for j in range(len(exp[r.index])-1))
    extra = new_edges - expected
    missing = expected - new_edges
    if sum(extra.values()) != internal:
        problems.append('internal chain links %d, expected %d' % (sum(extra.values()), internal))
    if missing:
        problems.append('missing %d remapped edges' % sum(missing.values()))
    return problems


def align(n, a): return (n + a - 1) // a * a


def free_va(m, size):
    """A 2 MiB aligned VA above every bank/control alias."""
    top = max(b[1] for b in m.banks)
    top = max(top, max(o[1] for o in m.control_objects))
    return align(top, 2 << 20) + (2 << 20)


def write_family(m, a, recs, exp, order, first):
    import json, shutil
    fam, out = Path(a.family), Path(a.out)
    if out.exists():
        raise SystemExit('%s exists' % out)
    shutil.copytree(fam, out)
    cf = json.loads((out/'controls/image.json').read_text())
    gj = json.loads((out/'graphs/image.json').read_text())
    # 1. the new driver-control object: ports (4 KiB) then every patched parameter block
    cursor = 0x20000      # [0, 4096) slot ports, [SNAP_OFF, +3*16*1536) tail snapshots of slots 1..3
    for c in order:
        if c.params is not None:
            cursor = align(cursor, 256)
            c.cb_off = cursor
            cursor += len(c.params)
    obj_bytes = align(cursor, 2 << 20)
    obj_va = a.control_va
    obj_alloc = max(o['allocation'] for o in cf['objects']) + 1
    blob = bytearray(obj_bytes)
    new_regions = []
    for c in order:
        if c.params is not None:
            blob[c.cb_off:c.cb_off+len(c.params)] = c.params
            addr = obj_va + c.cb_off
            bits_set(c.words, 1375, 1344, (addr >> 6) & 0xffffffff)
            bits_set(c.words, 1394, 1376, addr >> 38)
            new_regions.append(dict(cb=0, allocation=obj_alloc, offset=c.cb_off, bytes=len(c.params), va=addr))
    old_payload = cf['payload_bytes']
    with (out/'controls/controls.bin').open('ab') as f:
        f.write(blob)
    cf['objects'].append(dict(allocation=obj_alloc, bytes=obj_bytes, kind='driver-control', tier=0,
                              aliases=[dict(va=obj_va, offset=0, bytes=obj_bytes)]))
    t0 = cf['templates'][0]
    t0['versions'].append(dict(allocation=obj_alloc, source_offset=old_payload, bytes=obj_bytes))
    t0['constant_buffers'].extend(new_regions)
    cf['payload_bytes'] = old_payload + obj_bytes
    cf['slot_ports'] = dict(role='commit', offset=PORTS_ROLE_OFFSET, bytes=SLOTS*PORT_STRIDE, slots=SLOTS, stride=PORT_STRIDE)
    (out/'controls/image.json').write_text(json.dumps(cf, indent=1) + '\n')
    # 2. the graph payload: QMD records, then the patched pushes
    gb = bytearray((out/'graphs/programs.bin').read_bytes())
    t = next(x for x in gj['templates'] if x['name'] == a.template)
    base = align(len(gb), 8)
    gb.extend(b'\0' * (base - len(gb)))
    for c in order:
        gb.extend(struct.pack('<Q96I', c.new_va, *c.words))
    byold = {r.va: first[r.va] for r in recs}
    pubs = []
    for pub in t['publications']:
        push = []
        for e in pub['push']:
            raw = bytearray(m.graph_bin[e['source_offset']:e['source_offset']+e['bytes']])
            words = list(struct.unpack('<%dI' % (len(raw)//4), raw))
            roots = 0
            k = 0
            while k < len(words)-1:
                if words[k] == 0x200120ad:
                    words[k+1] = byold[words[k+1] << 8].new_va >> 8
                    roots += 1
                if words[k] == 0x206220c6:
                    # an inline copy of a QMD (address pair, then its 96 words): the same record, renumbered
                    old = (((words[k+1] & 0x1ff) << 32) | words[k+2]) << 8
                    c = byold[old]
                    words[k+1] = (words[k+1] & ~0x1ff) | (c.new_va >> 40)
                    words[k+2] = (c.new_va >> 8) & 0xffffffff
                    words[k+3:k+99] = c.words
                    k += 98
                k += 1
            at = align(len(gb), 4)
            gb.extend(b'\0' * (at - len(gb)))
            gb.extend(struct.pack('<%dI' % len(words), *words))
            push.append(dict(source_offset=at, bytes=e['bytes']))
        np = dict(pub); np['push'] = push
        pubs.append(np)
    # Each work publication names the MODEL fence address it completes, one per address, in capture
    # order: the source template's own list. The clone keeps its publications in that order, so the
    # n-th publication is the n-th address.
    addresses = [f['va'] for f in t['model_fences']]
    if len(addresses) == len(pubs) and len(set(addresses)) == len(addresses):
        for np, address in zip(pubs, addresses):
            np['fence'] = address
    # Templates this capture recorded before the field existed: name each publication's address from the
    # same build's Programs, matched by (kind, rows) and by its publication seqs.
    if a.fence_source:
        same = json.loads((Path(a.fence_source)/'image.json').read_text())['programs']
        names = {'window': 'window', 'draft-prompt': 'mtp-prefill', 'draft': 'mtp-draft'}
        for other in gj['templates']:
            if all('fence' in p for p in other['publications']):
                continue
            match = [p for p in same if names[other['kind']] == p['kind'] and p['rows'] == other['rows']]
            if len(match) != 1 or [x['seq'] for x in match[0]['publications']] != [x['seq'] for x in other['publications']]:
                raise SystemExit('no single source Program for %s' % other['name'])
            for pub, src in zip(other['publications'], match[0]['publications']):
                changed = [o['va'] for o in src['counter_observations'] if o['changed']]
                if len(changed) != 1:
                    raise SystemExit('%s publication %d has %d fences' % (other['name'], pub['seq'], len(changed)))
                pub['fence'] = changed[0]
    nt = dict(t)
    nt.update(name=a.name, kind='window-slots', source=a.name, qmd_offset=base, qmd_stride=392, qmds=len(order), publications=pubs)
    gj['templates'].append(nt)
    gj['payload_bytes'] = len(gb)
    (out/'graphs/programs.bin').write_bytes(bytes(gb))
    (out/'graphs/image.json').write_text(json.dumps(gj, indent=1) + '\n')
    print('wrote', out, 'template', a.name, 'qmds', len(order), 'control object %d KiB at %x' % (obj_bytes >> 10, obj_va))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', default='/workspaces/core/mtp-family/family')
    ap.add_argument('--cubins', default='/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels')
    ap.add_argument('--template', default='window-8')
    ap.add_argument('--out', help='new family directory to write (must not exist)')
    ap.add_argument('--name', default='window-8-g4x1')
    ap.add_argument('--noparams', action='store_true', help='clones keep the original parameter block (splice test, no new control object use)')
    ap.add_argument('--only', default=None, help='comma list of recipe keys to apply (others stay as captured); empty = none (bisecting)')
    ap.add_argument('--control-va', type=lambda x: int(x, 0), default=0)
    ap.add_argument('--fence-source', default=None, help='same-build Programs directory; fills a publication fence the source family predates')
    a = ap.parse_args()
    m = WindowMap(a.family, a.cubins, a.template)
    import json
    m.cf = json.loads((Path(a.family)/'controls/image.json').read_text())
    if not a.control_va:
        a.control_va = free_va(m, 0)
    only = None if a.only is None else set(x for x in a.only.split(',') if x)
    global PORTS_BASE
    for q in m.qmds():     # the commit role's GPU address: the index pointer of copy_indexed is io.commit + 4
        if 'copy_indexed' in q['name']:
            PORTS_BASE = struct.unpack_from('<Q', m.params(q, 64), 3*8)[0] - 4
            break
    assert PORTS_BASE, 'no copy_indexed'
    recs, exp = plan(m, ports_va=a.control_va, only=only, noparams=a.noparams)
    total = sum(len(v) for v in exp.values())
    kinds = collections.Counter(getattr(c, 'key', 'generic') for v in exp.values() for c in v)
    print('window-8 QMDs: %d  ->  %s QMDs for %d slots' % (len(recs), total, SLOTS))
    for k, v in kinds.most_common():
        print('  %-30s %d' % (k, v))
    order, first, last = assemble(m, recs, exp)
    problems = check(m, recs, exp, order, first, last)
    print('links: %d QMDs, problems: %s' % (len(order), problems or 'none'))
    if a.out and not problems:
        write_family(m, a, recs, exp, order, first)


if __name__ == '__main__':
    main()
