"""Immutable CPU roles and original plan operands for a Flash Image."""
import struct

NAMES = ('tok', 'step', 'pos', 'commit', 'ple', 'out', 'nf', 'x', 'ids',
         'w', 'seq', 'flag', 'flagA', 'flagB', 'plan_err', 'ymiss', 'plan', 'commitb')
HEADER = struct.Struct('<8sIIQII')
SHAPE = struct.Struct('<9Q')
PLAN = struct.Struct('<19Q4I')
ROLE = struct.Struct('<QQ')


def encode(roles, shape, max_tokens, plan, residency):
    """Keep addresses as model data; live values are never included."""
    cap, staging_cap = plan[10], plan[9]
    sizes = (16, (cap+1)*4, cap*4, cap*4, cap*8, cap*8, (cap+1)*4, staging_cap*8)
    body = SHAPE.pack(*shape)
    body += PLAN.pack(*plan[:8], *sizes, plan[8], plan[12], plan[13],
                      staging_cap, cap, plan[11], plan[14])
    body += b''.join(ROLE.pack(roles[name]['va'], roles[name]['bytes']) for name in NAMES)
    body += struct.pack('<QQII', *(residency[k] for k in ('va','bytes','layers','experts')))
    top_k, rem = divmod(roles['ids']['bytes'], max_tokens*4)
    if rem or top_k == 0:
        raise ValueError('Expert role size differs from the live window')
    return HEADER.pack(b'MOSLIV01', 2, HEADER.size, HEADER.size+len(body), max_tokens, top_k)+body
