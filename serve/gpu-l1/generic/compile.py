#!/usr/bin/env python3
"""Link captured opaque programs that already share one stock address space.

Only checkpoint labels are normalized; raw bytes and file offsets stay unchanged. The generic kernels-lane
compiler owns RM resources, QMDs, code, parameter bytes and dependencies.
"""
import argparse,importlib.util,json,os,struct,sys,tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];TOOLS=REPO/'serve/kernels'
sys.path.insert(0,str(TOOLS));sys.path.insert(0,str(REPO/'serve/gpu-l1'))

def load(name):
    spec=importlib.util.spec_from_file_location('family_'+name,TOOLS/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def view(image,dest,captures):
    # A family shares one immutable recording and its checkpoint page indices.
    # Relabel metadata instead of copying every opaque GPU byte per program.
    labels={}
    for phase,c in zip(['prompt-a','prompt-b'],captures):
        for suffix in ['before','after','sampled']:
            labels[c['label']+'-'+suffix]=phase+('-sampled'if suffix=='sampled'else'-g0-'+suffix)
    selected=dict(image,checkpoint_labels=labels)
    selected['rooted_graph_completions']=True
    selected['checkpoints']=[dict(s,label=labels[s['label']])for s in image['checkpoints']if s['label']in labels]
    assert len(selected['checkpoints'])==6,'Incomplete paired program checkpoints'
    (dest/'image.json').write_text(json.dumps(selected))
    return selected

def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('root',type=Path);a=p.parse_args()
    run=a.capture.resolve();root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    files=list(run.glob('programs-*.json'));assert len(files)==1,files
    programs=json.loads(files[0].read_text());pid=files[0].stem.split('-')[-1];raw=run/('events-'+pid+'.bin')
    state_reader=load('image-state');stream_reader=load('image-stream');native=load('image-native')
    base=root/'capture';base.mkdir(exist_ok=True)
    assert raw.is_file(),('No recorder payload',raw)
    link=base/'events-1.bin'
    if link.is_symlink()and link.resolve()!=raw:link.unlink()
    if not link.is_symlink():os.symlink(raw,link)
    (base/'reference.json').unlink(missing_ok=True)
    cache=os.environ.get('MODELOS_STATE_CACHE')
    if cache:
        image=json.loads(Path(cache).read_text())
        assert Path(image['raw']).resolve()==raw.resolve(),'State cache is from another recording'
        state_reader.restore_observer_tags(image)
        image['checkpoints']=[s for s in image['checkpoints']if s['label']!='family-before']
    else:image=state_reader.compile_state(base)
    last=image['checkpoints'][-1]
    # Select the real final checkpoint, which contains every retained graph.
    image['source_checkpoint']=last['label'];image['checkpoints'].insert(0,dict(last,label='family-before'))
    merged=None;family=[];launches=[];resets={};setup={};reference=json.loads((run/'reference.json').read_text())[1:]
    first_output=None;first_gate=None
    ordered=sorted(programs.items(),key=lambda p:(p[1]['kind']!='prefill',p[1]['tokens'],p[1]['batch']))
    for key,program in ordered:
        captures=program['captures'];assert len(captures)==2 and all('output'in c for c in captures),(key,captures)
        with tempfile.TemporaryDirectory(prefix='view-',dir=root)as temporary:
            dest=Path(temporary);v=view(image,dest,captures)
            streams=stream_reader.compile_streams(dest)
            current=[s for s in streams['launches']if s['phase'].startswith('prompt-a-')]
            assert current,(key,'no submissions')
            if merged is None:merged=streams
            else:
                channels={c['handle']:c for c in merged['channels']}
                for channel in streams['channels']:
                    assert channel['handle']not in channels or channels[channel['handle']]==channel,'Channel binding changed'
                    channels[channel['handle']]=channel
                merged['channels']=list(channels.values())
                merged['resources']=max((merged['resources'],streams['resources']),key=len)
            for s in streams['setup_updates']:setup[s['seq']]=s
            for reset in streams['counter_resets']:resets[reset['va']]=reset
            gates=[];gate_masks=[]
            for n,capture in enumerate(captures):
                out=capture['output'];state=next(s for s in v['checkpoints']if s['label']=='prompt-'+('a'if n==0 else'b')+'-sampled')
                data=state_reader.gpu_bytes(v,state,out['va'],out['bytes']);fmt='q'if out['dtype']=='torch.int64'else'i'
                tokens=list(struct.unpack('<'+fmt*(len(data)//struct.calcsize(fmt)),data));rows=next(row for row in reference if row['phase']==capture['phase'])['output_ids']
                assert len(tokens)==program['batch'],(key,'Sampler rows do not match the captured bucket',len(tokens),program['batch'])
                rows=rows if isinstance(rows[0],list)else[rows];index=0 if program['kind']=='prefill'else 1
                expected=[r[index]for r in rows];mask=[True]*len(tokens)
                if index==0 or len(rows)>1:
                    before=next(s for s in v['checkpoints']if s['label']=='prompt-'+('a'if n==0 else'b')+'-g0-before')
                    name='batch.input_ids'if index==0 else'buffers.input_ids'
                    slot=program['slots'][name];data=state_reader.gpu_bytes(v,before,slot['va'],slot['bytes'])
                    dtype='q'if slot['dtype']=='torch.int64'else'i';values=list(struct.unpack('<'+dtype*(len(data)//struct.calcsize(dtype)),data))
                    record=next(row for row in reference if row['phase']==capture['phase']);unused=list(range(len(rows)));order=[]
                    prompts=record['input_ids'];prompts=prompts if isinstance(prompts[0],list)else[prompts]
                    prefix=program.get('prefix_lengths')or[0]*program['batch']
                    extend=program.get('extend_lengths')or[program['tokens']//program['batch']]*program['batch']
                    cursor=0
                    for i in range(program['batch']):
                        length=extend[i]
                        matches=[r for r in unused if(prompts[r][prefix[i]:prefix[i]+length]==values[cursor:cursor+length]if index==0 else rows[r][:2]==[values[i],tokens[i]])]
                        assert matches,(key,'No stock request ordering',i)
                        chosen=matches[0];order.append(chosen);unused.remove(chosen)
                        if index==0:mask[i]=prefix[i]+length==len(prompts[chosen])
                        cursor+=length
                    expected=[rows[i][index]for i in order]
                # SGLang samples intermediate chunks too, then discards that
                # value. Only the final prompt chunk emits the worker's first
                # token. The full captured request is gated in capture.py.
                assert all(not valid or actual==want for actual,want,valid in zip(tokens,expected,mask)),(key,n,tokens,expected,mask)
                gates.append(tokens);gate_masks.append(mask)
            resident=[];grouped=False;group_reason='original separate graphs'
            if program.get('joined_graph'):
                from resident import updates,coalescible
                resident=updates(image,current,captures)
                grouped,group_reason=coalescible(image,streams,current)
                print('RESIDENT_PLAN',key,'publications',len(current),'grouped',grouped,group_reason,flush=True)
            first=len(launches);launches+=current
            family.append(dict(program,key=key,first=first,count=len(current),output=captures[0]['output'],gate=gates,gate_masks=gate_masks,resets=streams['counter_resets'],resident_updates=resident,grouped=grouped,group_reason=group_reason))
            if first_output is None and all(gate_masks[0]):first_output=captures[0]['output'];first_gate=gates[0]
            print('FAMILY_PROGRAM',key,'submissions',len(current),'gate',gates,flush=True)
    merged.update(launches=launches,setup_updates=sorted(setup.values(),key=lambda s:s['seq']),counter_resets=sorted(resets.values(),key=lambda r:r['va']))
    # The generic compiler's standalone gate is unused by the serving adapter.
    # Its descriptor is nevertheless an actual observed prefill output.
    assert first_output is not None,'The family needs a final prefill with an exact original-worker gate'
    image['sampled_output_gate']=[dict(phase='prompt-a',tokens=first_gate,order=list(range(len(first_gate))),reference_index=0,exact=True)]
    (base/'image.json').write_text(json.dumps(image));(base/'streams.json').write_text(json.dumps(merged))
    (base/'output-1-prompt-a.json').write_text(json.dumps({'output':first_output}))
    (base/'reference.json').write_text(json.dumps([dict(reference[0],phase='prompt-a')]))
    native.compile_image(base,root)
    maximum=max(len(ids)for case in reference for ids in(case['input_ids']if isinstance(case['input_ids'][0],list)else[case['input_ids']]))
    manifest=json.loads((root/'state.json').read_text());manifest.update(format='modelos-serving-family-v1',capture=str(run),programs=family,batch_size=max(p['batch']for p in family),max_request_prompt=maximum,reference=str(run/'reference.json'))
    (root/'family.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
