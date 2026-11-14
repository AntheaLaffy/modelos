"""The session state the prompt path writes, as the decode window reads it.

Input: the JSON of tools/offload/prefill_state.py, read from the same capture
as the Image's Programs. Each GDN layer's recurrent state and convolution
history, every QSA layer's INT8 K/V pools, scales and page table, and the PLE
history, and each QSA layer's indexer buffers with the rotary constants the window launched them
with. Only addresses and constants; the buffers' contents stay the Model's.
"""
import json
from pathlib import Path


def prepare(path):
    s = json.loads(Path(path).read_text())
    r = s['rope']
    if not s['qsa'] or s['gdn_conv'] <= s['gdn_state']:
        raise ValueError('Prompt-path state input differs')
    lines = ['struct mos_prefill_kv {mos_u64 k,v,k_scale,v_scale,page_table,idx_tail,idx_dead,idx_pooled,idx_block_pos;mos_u32 max_cells;};',
             f"#define MOS_PREFILL_QSA_LAYERS {len(s['qsa'])}U",
             'static const struct mos_prefill_kv mos_prefill_kv[MOS_PREFILL_QSA_LAYERS]={']
    lines += ['{%dULL,%dULL,%dULL,%dULL,%dULL,%dULL,%dULL,%dULL,%dULL,%dU},' % (
        q['k'], q['v'], q['k_scale'], q['v_scale'], q['page_table'], q['idx_tail'], q['idx_dead'], q['idx_pooled'],
        q['idx_block_pos'], q['max_cells']) for q in s['qsa']]
    lines += ['};']
    return lines, dict(path=str(path), qsa_layers=len(s['qsa']), source=s['source'], execution=dict(rotary=r,
        gdn_conv_offset=s['gdn_conv']-s['gdn_state'],ple_conv=s['ple_conv']))
