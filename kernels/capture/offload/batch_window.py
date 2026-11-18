#!/usr/bin/env python3
"""Plan a slot-group window from a captured solo window Program (offline; writes nothing).

The captured window-N Program is a chain of QMDs (record = VA + 96 words; word 12 = next QMD >> 8; a few jump over
side-stream branches). A slot-group window serves `slots` requests with one row each: the generic launches stay, every
session-state launch is cloned once per slot, spliced into the chain right after the original, with a parameter block
patched by a recipe (docs/proposals/flash-batch-window.md): session pointers move to the slot's bank, row pointers
advance by first*stride, the row-counting grid axis becomes the group's rows.

This file holds the splice/clone machinery, the recipes decoded so far, and a verifier. Kernels without a recipe are
reported, not guessed.  Usage: batch_window.py [--slots 4]
"""
import argparse, collections, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_map import WindowMap, short, PARAM_BASE

# The session banks are a capture's five contiguous 236-MiB allocations; their
# NVOS32 handles differ between captures (290..294 in the 20261105 one,
# 1543504529..1543504537 in the 20261118 one), so the bank is found by that
# size, and the handle is only a fallback for a capture whose handles are those.
SESSION_ALLOC = 290
SESSION_BYTES = 247463936
# word index = 8-byte index in the kernel's parameter block; ptr = relocate as session/row pointer
#   ('s', i): session pointer      ('r', i, stride_bytes): row pointer advanced by first*stride_bytes
#   grid axis that counts rows: 0..2 ; kind of grid edit: 'n' (= rows) or '2n'
RECIPES = {
    # mode 'clone': one clone per slot spliced after the original; 'group': patched in place (GdnGroups, one launch)
    # counts: ('c', word, shift, 'n') = the 32-bit field at that shift of that word becomes the group's rows
    'kv_append_q8': dict(mode='clone', words=[('s', k) for k in range(5)] + [('r', 5, 16), ('r', 6, 2048), ('r', 7, 2048)], grid=(2, '2n')),
    'block_scores_multi': dict(mode='clone', words=[('s', 0), ('s', 1), ('r', 2, 2048), ('r', 3, 16), ('r', 6, 8200)], counts=[('c', 4, 0, 'n')], grid=None),
    'attn_chunk_kernel_pre75': dict(mode='clone', words=[('s', k) for k in (3, 4, 5, 6, 9)] + [('r', 0, 24576), ('r', 10, 8204), ('r', 11, 16),
                                    ('r', 14, 817600), ('r', 15, 817600), ('r', 16, 817600)], grid=(2, 'n')),
    'append': dict(mode='clone', words=[('s', 6), ('s', 7), ('s', 8), ('s', 9), ('r', 0, 512), ('r', 1, 16)], counts=[('c', 2, 32, 'n')], grid=None),
    'gdn_conv_l2_multi': dict(mode='clone', words=[('s', 0), ('r', 1, 40960), ('r', 3, 40960)], grid=(1, 'n')),
    # one launch: grp = {state[8], keep[8], first[8], ntok[8], n} after the 14th word; the state word 0 is then unused
    'gdn_step_norm_multi': dict(mode='group', words=[('s', 0)], grid=(1, 'groups')),
    # PLE at layer 1 runs ROW BY ROW in the captured window (8 launches of each, one per row, each reading and
    # advancing the history): the row's launch takes its slot's history pointer in place; the padding rows 4..7 point at a
    # spare session bank's history. 'snap' = the same-SASS copy kernel (k_add alias) that snapshots the history after the row.
    'conv_residual_kernel': dict(mode='perrow', words=[('s', 0)]),
    'history_advance_kernel': dict(mode='perrow', words=[('s', 0)]),
    'k_gate_mul/ple_snap': dict(mode='perrow', words=[('s', 1)]),
    # the indexer tail snapshot (k_add alias, n=96): x = the layer's snapshot buffer (room for 4 slots, 384 B each: 't' = x + slot*384),
    # y = the slot's tail
    'k_gate_mul/idx_snap': dict(mode='clone', words=[('s', 1), ('t', 0, 384)]),
    # commit kernels (one launch each for all layers; the keep/index/position scalars come from a per-slot commit port: 'k')
    'gdn_conv_commit_layers': dict(mode='clone', words=[('s', 0), ('r', 2, 40960), ('k', 5, 0)], grid=None),
    'gdn_step_commit_layers': dict(mode='clone', words=[('s', 0), ('r', 2, 40960), ('r', 5, 192), ('r', 6, 192), ('k', 9, 0)], grid=None),
    'copy_indexed': dict(mode='clone', words=[('s', 0), ('r', 1, 368640), ('k', 3, 4)], grid=None),
    # indexer append_layers: tail/dead/pooled/block_pos of 12 layers (words 37-48, 53-64, 69-80, 85-96), tail_src (21-32, snapshot, +slot*384),
    # raw0 (word 0) += first*512, positions (word 2) and n_steps (word 3 high) from the commit port
    'append_layers': dict(mode='clone', words=[('s', k) for k in list(range(37, 49))+list(range(53, 65))+list(range(69, 81))+list(range(85, 97))]
                          + [('t', k, 384) for k in range(21, 33)] + [('r', 0, 512), ('k', 2, 8)], counts=[('c', 3, 32, 'n')], grid=None),
}
GENERIC = ('block_topk_cluster', 'attn_merge_v2')


def session_bank(banks, params=()):
    """The session bank among `banks` (va_lo, va_hi, allocation) tuples.

    A capture has five banks of `SESSION_BYTES`; one is the per-slot session
    state and another is the spare the padding rows use, so the size alone does
    not name it. The handle only does for the capture it was read off, and there
    the window's own parameter words settle it best: the session bank is the one
    they point into most (`params` is that list of parameter blocks).
    """
    shared = [b for b in banks if b[1] - b[0] == SESSION_BYTES]
    if not shared:
        return next(b for b in banks if b[2] == SESSION_ALLOC)
    if any(b[2] == SESSION_ALLOC for b in shared):
        return next(b for b in shared if b[2] == SESSION_ALLOC)
    if not params:
        raise ValueError('A session bank needs the window parameter words to tell it from the spare')
    hits = collections.Counter()
    for block in params:
        for k in range(0, len(block) - 7, 8):
            value = struct.unpack_from('<Q', block, k)[0]
            for bank in shared:
                if bank[0] <= value < bank[1]:
                    hits[bank[2]] += 1
    return next(b for b in shared if b[2] == hits.most_common(1)[0][0])


def session_words(params, bank):
    return [k for k in range(0, len(params)-7, 8) if bank[0] <= struct.unpack_from('<Q', params, k)[0] < bank[1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', default='/workspaces/core/mtp-family/family')
    ap.add_argument('--cubins', default='/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels')
    ap.add_argument('--template', default='window-8')
    ap.add_argument('--slots', type=int, default=4)
    a = ap.parse_args()
    m = WindowMap(a.family, a.cubins, a.template)
    session = session_bank(m.banks)
    todo, done, generic, clones = {}, {}, 0, 0
    for q in m.qmds():
        name = short(q['name'])
        params = m.params(q, 2048) or b""
        hits = session_words(params, session)
        if not hits:
            generic += 1
            continue
        key = next((k for k in sorted(RECIPES, key=len, reverse=True) if k in name), None)
        if key is None and 'q36_engine' in q['name'] and len(params) >= 24:
            n = struct.unpack_from('<q', params, 16)[0]
            key = 'k_gate_mul/ple_snap' if n == 23040 else ('k_gate_mul/idx_snap' if n == 96 else None)
        if key is None:
            todo.setdefault(name[:50], [0, 0])[0] += 1
            todo[name[:50]][1] += len(hits)
            continue
        # recipe sanity: the session words named by the recipe are exactly the session words found
        named = sorted(8*i for kind, i, *r in RECIPES[key]['words'] if kind == 's')
        if named != hits:
            print('RECIPE MISMATCH', name[:50], 'qmd', q['index'], 'found', hits, 'recipe', named)
            continue
        done.setdefault(key, 0)
        done[key] += 1
        clones += a.slots
    print('generic launches (no session pointer): %d' % generic)
    print('recipes verified against the captured words:', done, '-> %d cloned QMDs for %d slots' % (clones, a.slots))
    print('kernels with session pointers and NO recipe yet:')
    for k, (n, h) in sorted(todo.items(), key=lambda x: -x[1][0]):
        print('  %-52s qmds %3d session words %3d' % (k, n, h))


if __name__ == '__main__':
    main()
