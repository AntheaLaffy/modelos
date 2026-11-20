"""Read-only first-layer state extents from original decode/prefill parameters."""
import struct

PREFILL_NAMES=('input_norm','qkvz','ba','convolution','q_norm','k_norm','g','beta','cumulative','kkt','w','u','v_new','output')

def prefill_probes(work,workspace,geometry,chunk):
    """Same diagnostic layout as observation::Geometry; no GPU or state grant."""
    from tests.support.gpu_observation import stage_views
    if not work or chunk<=0:raise ValueError('Original prefill work/chunk unavailable')
    classic=stage_views(workspace,**geometry)
    at=(max(v['address']+v['bytes']for v in classic)-workspace+255)&~255
    first=1 if len(work)>2 else 0;selected=[];start=0
    for i,w in enumerate(work):
        if i in {first,len(work)-1}:
            rows=min(w['count'],64)
            selected.append(dict(sequence=i,work=dict(w),rows=rows,flattened_start=start+w['count']-rows,position=w['position']+w['count']-rows))
        start+=w['count']
    g=geometry;heads=g['gates']//2;keys=(g['packed']-2*g['value'])//2
    columns=[g['hidden'],g['packed'],g['gates'],g['packed']-g['value'],keys,keys,heads,heads,heads,heads*chunk,*([g['value']]*4)]
    views=[]
    for i,(name,width)in enumerate(zip(PREFILL_NAMES,columns)):
        size=4 if 6<=i<=8 else 2
        for slot,s in enumerate(selected):
            views.append(dict(s,name=name,index=i,address=workspace+at+slot*64*width*size,bytes=s['rows']*width*size,
                columns=width,dtype='torch.float32'if size==4 else'torch.bfloat16',file='prefill-%02d-sequence-%d.bin'%(i,s['sequence'])))
        at=(at+2*64*width*size+255)&~255
    return views


def layout(conv,recurrent,*,rows,key_heads,value_heads,key_dim,value_dim,conv_width,state_slots,mode='decode'):
    if mode not in ('decode','prefill'):raise ValueError('Unknown original GDN operation')
    sizes=(88,96)if mode=='decode'else(80,112)
    if (len(conv),len(recurrent))!=sizes or min(rows,key_heads,value_heads,key_dim,value_dim,state_slots)<=0 or conv_width<2:
        raise ValueError('Original GDN ABI/geometry unavailable')
    word=lambda p,at:struct.unpack_from('<Q',p,at)[0]
    ci,ri,cs,rs=(64,64,48,56)if mode=='decode'else(24,56,16,48)
    if word(conv,ci)!=word(recurrent,ri):raise ValueError('Convolution/recurrence use different state indices')
    channels=2*key_heads*key_dim+value_heads*value_dim
    result=dict(mode=mode,rows=rows,state_slots=state_slots,indices=dict(address=word(conv,ci),bytes=rows*4),
        banks=[dict(name='conv',address=word(conv,cs),cell_bytes=channels*(conv_width-1)*2,dtype='torch.bfloat16'),
               dict(name='ssm',address=word(recurrent,rs),cell_bytes=value_heads*key_dim*value_dim*4,dtype='torch.float32')])
    if mode=='prefill':
        if word(conv,40)!=word(recurrent,72):raise ValueError('Convolution/recurrence use different sequence boundaries')
        stride=struct.unpack_from('<I',recurrent,64)[0]
        if stride!=value_heads*key_dim*value_dim:raise ValueError('Original prefill state slot stride differs from schema')
        result['tables']=[dict(name='has_initial',address=word(conv,32),bytes=rows,format='B'),
            dict(name='indptr',address=word(conv,40),bytes=(rows+1)*4,format='i'),
            dict(name='chunk_offsets',address=word(recurrent,80),bytes=(rows+1)*8,format='q')]
        result['state_stride_elements']=stride
    return result


def cells(plan,indices,work,*,selected_only=False):
    if len(indices)!=plan['rows'] or len(work)>plan['rows']:raise ValueError('Actual work/index extents differ')
    result=[]
    for row,w in enumerate(work):
        if selected_only and row!=plan['rows']-1:continue
        slot=indices[row];item=dict(row=row,slot=slot,work=dict(w),views=[]);result.append(item)
        if not 0<=slot<plan['state_slots']:
            item['unavailable']='Actual Request has no state slot';continue
        item['views']=[dict(name=b['name'],address=b['address']+slot*b['cell_bytes'],bytes=b['cell_bytes'],dtype=b['dtype'])for b in plan['banks']]
    return result


def preceding(previous,current,intervening=()):
    """An adjacent same-Request/slot completed Step supplies the prior state."""
    rows=[r for r in previous if r['work']['request']==current['work']['request']]
    if len(rows)!=1:raise ValueError('Previous completed Program has no unique matching Request')
    row=rows[0]
    for program in intervening:
        if 'error' in program or any(w['request']==current['work']['request']for w in program['batch']):
            raise ValueError('Intervening Program touches this Request or is unavailable')
    if row['slot']!=current['slot'] or row['work']['position']+row['work']['count']!=current['work']['position']:
        raise ValueError('Request slot/position is not adjacent; cannot claim state before current Step')
    return row
