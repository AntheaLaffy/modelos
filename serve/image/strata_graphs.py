"""Admit actual Flash work QMDs/PBs; keep driver context adoption explicit."""
import json
from pathlib import Path
import re
import struct


def prepare(config, header):
    header=Path(header)
    if config is None:
        header.write_text('#define MOS_STRATA_GRAPH_TEMPLATES 0U\n')
        return None
    directory=Path(config['directory']);m=json.loads((directory/'image.json').read_text())
    if (m.get('format')!='modelos-strata-graph-inputs-v1' or
            m.get('model')!='Qwen3.8-Flash-Next IQ3_S' or
            not re.fullmatch('[0-9a-f]{40}',m.get('producer_commit','')) or m['payload']!='graphs.bin'):
        raise ValueError('Unsupported graph input identity')
    payload=directory/'graphs.bin'
    if payload.is_symlink() or payload.stat().st_size!=m['payload_bytes']:
        raise ValueError('Changed graph input size')
    live_path=config.get('live_bindings');live=None;contracts={}
    if live_path:
        live=json.loads(Path(live_path).read_text())
    contexts=[]
    temporary=header.with_suffix('.next');rows=[];names=set()
    try:
        with payload.open('rb') as source,temporary.open('w') as out:
            out.write('#include "graph.h"\n')
            def read(at,n):
                if at<0 or n<=0 or at>m['payload_bytes'] or n>m['payload_bytes']-at:
                    raise ValueError('Invalid graph source extent')
                source.seek(at);block=source.read(n)
                if len(block)!=n:raise ValueError('Truncated graph source')
                return block
            for t in m['templates']:
                name=t['name'];count=t['qmds']
                if name not in ('decode','prefill') or name in names or count<=0 or t['qmd_stride']!=392 or t['qmd_offset']&7:
                    raise ValueError('Invalid work template')
                names.add(name);previous=0;counter_sizes={};contracts[name]={}
                contexts.append(context(source,t,m,read))
                out.write(f'static const struct mos_strata_qmd_source strata_graph_{name}_qmds[]={{\n')
                for i in range(count):
                    values=struct.unpack('<Q96I',read(t['qmd_offset']+i*392,392));va,*words=values
                    if va<=previous or va&255 or (words[14]>>20)&15!=5:
                        raise ValueError('Invalid/unsorted source QMD')
                    for k,low in enumerate((15,24,28)):
                        control=words[9+k//2]>>(16*(k%2))
                        if control&1:
                            span={0:16,1:4,2:8}.get((control>>1)&3)
                            address=words[low]|((words[low+1]&0x1ffffff)<<32)
                            if not span or not address or address&3 or address+span>1<<57:
                                raise ValueError('Invalid MODEL release extent')
                            counter_sizes[address]=max(counter_sizes.get(address,0),span)
                    q=int.from_bytes(struct.pack('<96I',*words),'little');bits=lambda hi,lo:(q>>lo)&((1<<(hi-lo+1))-1)
                    cb0=(bits(1375,1344)|(bits(1394,1376)<<32))<<6 if bits(1856,1856) else 0
                    contracts[name][va]=((bits(1055,1024)|(bits(1076,1056)<<32))<<4,cb0,bits(1407,1395)<<4)
                    previous=va;out.write('{%dULL,{'%va+','.join('0x%xU'%w for w in words)+'}},\n')
                out.write('};\n')
                fences={f['va']:f for f in t['model_fences']}
                if not counter_sizes or set(fences)!=set(counter_sizes) or len(fences)!=len(t['model_fences']):
                    raise ValueError('MODEL fences differ from enabled QMD releases')
                out.write(f'static const struct mos_strata_counter_binding strata_graph_{name}_counters[]={{\n')
                for address,size in sorted(counter_sizes.items()):
                    f=fences[address]
                    if f['width'] not in (4,8) or f['width']>size or f['value']<0 or f['value']>=1<<(8*f['width']):
                        raise ValueError('Invalid observed MODEL fence payload')
                    out.write('{%dULL,0,%dU,0},\n'%(address,size))
                out.write('};\n')
                out.write(f'static const struct mos_strata_graph_fence strata_graph_{name}_fences[]={{\n')
                for address in sorted(counter_sizes):out.write('{0,%dULL,%dU},\n'%(fences[address]['value'],fences[address]['width']))
                out.write('};\n')
                publications=[p for p in t['publications'] if p['work']]
                channels={p['channel'] for p in publications}
                if not publications or len(channels)!=1:
                    raise ValueError('Work template needs a single explicitly bound context')
                descriptors=[];command_bytes=0
                for i,p in enumerate(publications):
                    size=sum(e['bytes'] for e in p['push'])
                    if size<20 or size&3 or size//4>=1<<21:
                        raise ValueError('Invalid native work publication size')
                    block=b''.join(read(e['source_offset'],e['bytes']) for e in p['push'])
                    h,hi,lo,value,flags=struct.unpack_from('<5I',block,len(block)-20);tail=p['completion']
                    if h!=0x200426c0 or hi&~0x1ffffff or (hi<<32|lo)!=tail['va'] or value!=tail['expected'] or flags not in (0,4) or tail['va']&15:
                        raise ValueError('Invalid four-word work completion')
                    out.write(f'static const unsigned char strata_graph_{name}_push_{i}[]={{'+','.join(str(b) for b in block)+'};\n')
                    descriptors.append((i,tail['va'],size,value));command_bytes+=size
                out.write(f'static const struct mos_strata_push_source strata_graph_{name}_publications[]={{\n')
                for i,va,size,value in descriptors:out.write(f'{{strata_graph_{name}_push_{i},{va}ULL,{size}U,{value}U}},\n')
                out.write('};\nstatic const struct mos_strata_frame_source strata_graph_%s_source={strata_graph_%s_qmds,strata_graph_%s_publications,%dU,%dU};\n'%(name,name,name,count,len(descriptors)))
                rows.append(dict(name=name,qmds=count,publications=len(descriptors),command_bytes=command_bytes,source_channel=next(iter(channels)),model_fences=len(t['model_fences'])))
            if names!={'decode','prefill'}:raise ValueError('Both work templates required')
            if contexts[0]!=contexts[1]:raise ValueError('Compute context requires per-template storage')
            ctx=contexts[0]
            out.write('struct strata_graph_context_binding {mos_u64 local_window,shared_window,local_bytes,valid_bytes,pool_bytes;mos_u32 local_size_hi,local_size_lo,local_count,qmd_version,spa_version,texture_version,header_limit,sampler_limit;};\n')
            out.write('static const struct strata_graph_context_binding strata_graph_context={'+','.join('%dULL'%ctx[k] for k in ('local_window','shared_window','local_bytes','valid_bytes','pool_bytes'))+','+','.join('%dU'%ctx[k] for k in ('local_size_hi','local_size_lo','local_count','qmd_version','spa_version','texture_version','header_limit','sampler_limit'))+'};\n')
            out.write('static const mos_u32 strata_graph_context_cwd[]={'+','.join('%dU'%v for v in ctx['cwd'])+'};\n')

            if live is not None:
                if (live.get('format')!='modelos-strata-live-bindings-v1' or live['model']!=m['model'] or
                        not re.fullmatch('[0-9a-f]{40}',live.get('producer_commit','')) or
                        live['source_run']!=m['source_run'] or live['source_pack']!=m['source_pack'] or
                        Path(live['graphs']).resolve()!=directory.resolve() or live['graph_producer_commit']!=m['producer_commit']):
                    raise ValueError('Live routing input differs from admitted source graphs')
                r=live['residency']
                if (r['layers'],r['experts'],r['bytes'])!=(48,512,98304) or not r['va'] or r['va']&3 or r['va']+r['bytes']>1<<47:
                    raise ValueError('Invalid live residency table extent')
                selected=set()
                for t in live['templates']:
                    name=t['name'];refs=t['references']
                    if name not in names or name in selected or len(refs)!=48 or {v['layer'] for v in refs}!=set(range(48)) or len({v['qmd'] for v in refs})!=48:
                        raise ValueError('Incomplete live48-layer routing bindings')
                    selected.add(name)
                    for v in refs:
                        contract=contracts[name].get(v['qmd'])
                        if (not contract or contract[:2]!=(v['program'],v['cb0']) or
                                v['param_base']<0 or v['param_base']+64>contract[2] or
                                v['residency']!=r['va']+v['layer']*2048 or v['rows']!=(1 if name=='decode' else 8)):
                            raise ValueError('Live routing argument differs from actual QMD template')
                if selected!=names:raise ValueError('Both live routing templates required')
                out.write('#define MOS_STRATA_LIVE_RESIDENCY 1U\n')
                out.write('struct strata_residency_binding {mos_u64 va,bytes;mos_u32 layers,experts;};\n')
                out.write('static const struct strata_residency_binding strata_live_residency={%dULL,%dULL,%dU,%dU};\n'%(r['va'],r['bytes'],r['layers'],r['experts']))
            else:out.write('#define MOS_STRATA_LIVE_RESIDENCY 0U\n')

            out.write('#define MOS_STRATA_GRAPH_TEMPLATES 2U\n')
            out.write('#define MOS_STRATA_GRAPH_PUBLICATIONS_MAX %dU\n'%max(r['publications'] for r in rows))
            out.write('#define MOS_STRATA_GRAPH_COUNTERS_MAX %dU\n'%max(r['model_fences'] for r in rows))
        temporary.replace(header)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(directory=str(directory),producer_commit=m['producer_commit'],templates=rows,
        live_bindings=dict(manifest=str(live_path),producer_commit=live['producer_commit'],residency=live['residency']) if live is not None else None,
        source_run=m['source_run'],source_pack=m['source_pack'],context=contexts[0],
        boundary='Actual work QMDs/PBs and original native tail descriptors; driver configurations excluded; context/window/overflow bindings, model inputs and execution remain caller obligations')


def context(source, template, manifest, read):
    """Fold ALL maintenance on the source context share, not just work's FIFO.

    CUDA configures local backing on its primary channel; other work channels
    share it. Its LOW QMD size is zero but HIGH is nonzero. Keep real backing
    geometry and virtual windows; never restore captured stack contents.
    """
    state={};cwd=[]
    for p in sorted(template['publications'],key=lambda p:p['seq']):
        if p['work']:continue
        block=b''.join(read(e['source_offset'],e['bytes']) for e in p['push'])
        words=struct.unpack('<%dI'%(len(block)//4),block);at=0
        while at<len(words):
            h=words[at];op=h>>29;sub=(h>>13)&7;method=(h&0x1fff)*4;n=(h>>16)&0x1fff
            if not h:at+=1;continue
            if op==4:pairs=[(method,n)]
            elif op in (1,3,5) and n and at+1+n<=len(words):
                pairs=[(method+4*(i if op==1 else min(i,1) if op==5 else 0),v) for i,v in enumerate(words[at+1:at+1+n])]
            else:raise ValueError('Invalid context maintenance packet')
            for method,value in pairs:
                if sub==1:
                    state[method]=value
                    if method==0x248 and value not in cwd:cwd.append(value)
            at+=1 if op==4 else n+1
    required=(0x790,0x794,0x7b0,0x7b4,0x2a0,0x2a4,0x2e4,0x2e8,0x2ec,0x200,0x204,0x208,0x288,0x310,0x7ac,0x157c,0x1564)
    if any(k not in state for k in required):raise ValueError('Incomplete context-share maintenance')
    plan=json.loads((Path(manifest['source_run'])/'capture/native-plan.json').read_text())
    address=state[0x790]<<32|state[0x794]
    matches=[p for p in plan['mappings'] if p['va']==address and not p['offset']]
    if len(matches)!=1 or matches[0]['bytes']&((2<<20)-1):raise ValueError('Unbound local backing extent')
    return dict(local_window=state[0x7b0]<<32|state[0x7b4],shared_window=state[0x2a0]<<32|state[0x2a4],
        local_bytes=matches[0]['bytes'],valid_bytes=state[0x208],pool_bytes=plan['allocations'][1]['size'],
        local_size_hi=state[0x2e4],local_size_lo=state[0x2e8],local_count=state[0x2ec],qmd_version=state[0x288],
        spa_version=state[0x310],texture_version=state[0x7ac],header_limit=state[0x157c],sampler_limit=state[0x1564],cwd=cwd)
