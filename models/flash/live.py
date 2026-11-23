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


def native(geometry, arguments, *, cache_blob):
    """Native deployment declaration, with no CPU/GPU pointer or port payload.

    Window/draft limits follow generate.cpp's spec/suffix/lookup options;
    actual port geometry/storage belongs to WindowPortsLayout/NativeMtpFrame.
    """
    import argparse
    import math
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--max-context',type=int,required=True)
    parser.add_argument('--batch',type=int)
    parser.add_argument('--spec',type=int,default=0)
    parser.add_argument('--suffix-draft',type=int,default=3)
    parser.add_argument('--lookup-chain',type=int,default=0)
    parser.add_argument('--mtp')
    parser.add_argument('--mtp-max-t',type=int,default=0)
    parser.add_argument('--mtp-window',type=int,default=32768)
    parser.add_argument('--spec-min-p',type=float,default=0)
    parser.add_argument('--pcie-frac',type=float,default=0.55)
    parser.add_argument('--pcie-mode',choices=('auto','dma','direct','kernel'),default='auto')
    args,_=parser.parse_known_args(arguments)
    spec=args.spec;draft_cap=max(0,args.mtp_max_t)
    if args.suffix_draft>0 and spec>=2 and draft_cap==0:
        draft_cap=spec;spec=min(spec+2,8)
    if args.lookup_chain>0 and spec>=2:
        if draft_cap==0:draft_cap=spec
        spec=max(spec,min(max(spec,draft_cap)+min(args.lookup_chain,7),8))
    capacity=max(1,min(spec,8),min(args.batch or 0,8))
    mtp=bool(args.mtp and args.spec>=2)
    batch=args.batch is not None and args.batch>0
    shape=[geometry[k] for k in ('heads','kv_heads','head_dim','rope_dims','idx_heads','idx_dim')]
    shape += [4,geometry['idx_top_k'],4] # Registered QSA index block/page geometry.
    body=SHAPE.pack(*shape)
    pcie=min(256,max(0,math.floor(args.pcie_frac*256+0.5)))
    body+=PLAN.pack(*([0]*18),cache_blob,16,capacity*geometry['top_k'],
                    1 if args.pcie_mode=='direct' else 2,pcie)
    body+=bytes(len(NAMES)*ROLE.size)
    body+=struct.pack('<QQII',0,0,geometry['layers'],geometry['experts'])
    if mtp:
        drafts=min(capacity,draft_cap or spec)-1
        body+=bytes(6*ROLE.size)
        body+=struct.pack('<QQ6I',args.max_context,0,geometry['heads'],capacity,drafts,
            struct.unpack('<I',struct.pack('<f',args.spec_min_p))[0],geometry['hc'],geometry['n'])
    else:
        body+=bytes(136)
    body+=struct.pack('<IIQQII',args.batch if batch else 1,0,0,0,752,int(batch))
    body+=struct.pack('<Q',max(0,args.mtp_window) if mtp else 0)
    return HEADER.pack(b'MOSLIV01',7,HEADER.size,HEADER.size+len(body),capacity,geometry['top_k'])+body
