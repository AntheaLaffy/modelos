"""Reject retained pre-policy custom programs before a native build or run."""

RETIRED_ENTRIES = frozenset({
    'image_rms_norm', 'image_add_rms_norm', 'image_silu_mul',
    'qkv_norm_rope_store', 'unsplit',
})


def reject_retired_programs(manifest):
    found = {p['entry'] for p in manifest['layout']['programs']} & RETIRED_ENTRIES
    if found:
        raise ValueError('Carrier still contains retired custom GPU entries: ' +
                         ', '.join(sorted(found)))
