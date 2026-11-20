"""Read-only first-layer state extents from original decode/prefill parameters."""
import struct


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
