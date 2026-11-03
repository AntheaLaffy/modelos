#!/usr/bin/env python3
"""Object integration over serve's pushed executor; no launch or cubin changes.

Only edits a private generated source tree. Serve still owns submit/fence/RM;
kernels still owns the recorded graph. Conservative B4/B16 refill replays the
captured full prefill at stable owner rows. It recomputes live immutable prompt
KV, without touching decode suffixes; this costs work but removes cohort waits.
"""
import json,re,sys
from pathlib import Path

repo=Path(__file__).resolve().parents[2]
installer=repo/'serve/gpu-l1/production/install.py'
# The pushed binder supports B16; the serve installer's old assertion does not.
arguments=sys.argv[1:]
source=installer.read_text().replace('assert batch in (1,4)', 'assert batch in (1,4,16)')
exec(compile(source,str(installer),'exec'),{'__file__':str(installer),'__name__':'__main__'})
root=Path(arguments[0]);batch=json.loads((Path(arguments[1])/'binding.json').read_text())['batch_size']
engine=root/'linux/init/modelos_l1/production-engine.h';s=engine.read_text()
transport=root/'linux/init/modelos_serve/core_transport.c'
t=transport.read_text().replace('events[8]','events[16]').replace('i<8;i++','i<16;i++')
if batch==1:
    # Exact keys, scope, publication and reuse decisions move out of the engine.
    # This recorded B1 layout preserves positions 1..3 in place. It has one
    # mutable suffix, so no physical sharing/copy claim is made.
    s=s.replace(',prefix_key[3]', '').replace('static bool prefix_valid;', '')
    s=s.replace(' bool hit=prefix_valid&&w->count>=3&&!memcmp(prompt,prefix_key,sizeof(prefix_key));\n int root=production_prefill_root(w->count,hit?3:0);',
                ' int root=production_prefill_root(w->count,w->position);')
    s=s.replace('if(root<0&&production_prefill_root(w->count,0)<0)', 'if(root<0)')
    s=s.replace(' if(w->position)return -EINVAL;', ' if(w->position!=0&&w->position!=3)return -EINVAL;')
    begin=s.index(' /* Match the witnessed SGLang radix-prefix behavior.')
    end=s.index(' int root=production_prefill_root(w->count,prefix);',begin)
    s=s[:begin]+' unsigned prefix=w->position;\n'+s[end:]
    s=s.replace(' if(root<0){prefix=0;root=production_prefill_root(w->count,0);}', '')
    s=s.replace(' if(!ret&&!prefix&&w->count>=3){memcpy(prefix_key,prompt_ids,sizeof(prefix_key));prefix_valid=true;}', '')
    s=s.replace('int mos_engine_prefix(u32 op,const struct mos_work *w){return -EOPNOTSUPP;}',
        'int mos_engine_prefix(u32 op,const struct mos_work *w){\n'
        ' if(op==0)return w->count==3?0:-EINVAL;\n'
        ' if(op==3)return 0;\n'
        ' return production_owner==w->request&&production_slot==w->handle.slot?0:-EINVAL;\n}\n')
    # The snapshot provides p3 only for the short profiles. Full 128 stays p0.
    t=t.replace('ret=mos_init(rr);if(!ret&&prefix_mode>=0)ret=mos_prefix_configure(prefix_mode);',
        'ret=mos_init(rr);if(!ret)ret=mos_prefix_layout(prefix_mode!=0,3,127,0,0);')
else:
    assert 'if(cohort_active||slot>=PRODUCTION_BATCH' in s
    s=s.replace('if(cohort_active||slot>=PRODUCTION_BATCH', 'if(slot>=PRODUCTION_BATCH')
    s=re.sub(r'bool mos_engine_ready\(void\)\{[^\n]*\}\n', '', s)
    s=s.replace('   if(count!=PRODUCTION_BATCH)return -EINVAL;\n   prefix_base[owner]=row*128;\n   if(active&&(w->count!=128||position))return -EINVAL;',
        '   prefix_base[row]=row*128;\n   if(active&&(w->count!=128||position))return -EINVAL;')
    s=s.replace('active?prompt_ids[owner][p]:0', 'production_owner[row]?prompt_ids[row][p]:0')
    s=s.replace('512+owner*128', 'PRODUCTION_BATCH*128+owner*128')
    s=s.replace('PRODUCTION_BATCH*2048-512+row*128', 'PRODUCTION_BATCH*2048-PRODUCTION_BATCH+row+1')
    # Prefill's fixed output rows are owner slots; decode uses compact work rows.
    s=s.replace('PRODUCTION_META_IDS+row*8));if(out[row]',
                'PRODUCTION_META_IDS+(phase?row:work[row].handle.slot)*8));if(out[row]')
    # Objects own readiness and admission; transport must never wait for a cohort.
    t=t.replace('  if(!mos_engine_ready()){usleep_range(100,200);continue;}', '').replace('bool mos_engine_ready(void);', '')
    t=t.replace('  /* The witnessed prefill ABI is a full contiguous cohort, not continuous\n   * batching. Leave admission unlocked while all cohort members arrive. */',
                '  /* Rust admits and schedules newcomers at each fenced step. */')
    # Stable rows must fit in the request table; B16 uses the same typed ABI.
    assert 'cohort_active||' not in s
engine.write_text(s);transport.write_text(t)
print('OBJECT_PRODUCTION_INSTALLED',root,'batch',batch)
