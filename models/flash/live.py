"""Immutable CPU roles and original plan operands for a Flash Image."""
import struct

NAMES = ('tok', 'step', 'pos', 'commit', 'ple', 'out', 'nf', 'x', 'ids',
         'w', 'seq', 'flag', 'flagA', 'flagB', 'plan_err', 'ymiss', 'plan', 'commitb')
HEADER = struct.Struct('<8sIIQII')
SHAPE = struct.Struct('<9Q')
PLAN = struct.Struct('<19Q4I')
ROLE = struct.Struct('<QQ')


def encode(roles, shape, max_tokens, plan, residency, draft=None, slots=None, *, templates=None):
    """Keep addresses as model data; live values are never included."""
    cap, staging_cap = plan[10], plan[9]
    sizes = (16, (cap+1)*4, cap*4, cap*4, cap*8, cap*8, (cap+1)*4, staging_cap*8)
    body = SHAPE.pack(*shape)
    body += PLAN.pack(*plan[:8], *sizes, plan[8], plan[12], plan[13],
                      staging_cap, cap, plan[11], plan[14])
    body += b''.join(ROLE.pack(roles[name]['va'], roles[name]['bytes']) for name in NAMES)
    body += struct.pack('<QQII', *(residency[k] for k in ('va','bytes','layers','experts')))
    if draft is None:
        body += bytes(136)
    else:
        body += b''.join(ROLE.pack(draft[k],draft['bytes'][k]) for k in
                         ('tokens','steps','positions','row','drafts','probabilities'))
        body += struct.pack('<QQ6I', draft['context'],draft['window'],draft['heads'],draft['max_rows'],
                            draft['max_drafts'],struct.unpack('<I',struct.pack('<f',draft['min_p']))[0],
                            draft['hc'],draft['embedding'])
    top_k, rem = divmod(roles['ids']['bytes'], max_tokens*4)
    if rem or top_k == 0:
        raise ValueError('Expert role size differs from the live window')
    slots = slots or dict(count=1,ranges=[],port_va=0,port_bytes=0)
    count=slots['count'];rows=slots['ranges']
    if count<1 or any(len(dest)!=count-1 for _,_,dest in rows):
        raise ValueError('Slot view count differs from the Image slot geometry')
    body += struct.pack('<IIQQII',count,len(rows),slots['port_va'],slots['port_bytes'],752,0)
    body += b''.join(struct.pack('<'+'Q'*(count+1),size,base,*dest) for base,size,dest in rows)
    # Protocol field 16 is MtpDrafter::Rin_, retained separately from
    # window_R_ (field 15). Old captures keep their v4 roles unchanged.
    version = 4
    if draft is not None and 'input' in draft:
        version = 5
        body += ROLE.pack(draft['input'], draft['max_rows']*draft['hc']*draft['embedding']*4)
        # Append patch sites belong to opaque templates. A composed-only
        # Image keeps the same typed drafter input through the existing v5
        # extension, without references to Programs it does not carry.
        if 'appends' in draft and (templates is None or templates):
            version = 6
            appends = draft['appends']
            body += struct.pack('<II',len(appends),0)
            for site in appends:
                constants = bytes.fromhex(site['constants'])
                body += struct.pack('<4I',site['template'],site['qmd'],site['parameters'],len(constants))
                body += constants
    return HEADER.pack(b'MOSLIV01', version, HEADER.size, HEADER.size+len(body), max_tokens, top_k)+body
