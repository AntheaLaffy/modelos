"""Retained rotary operands for the prompt weight directory.

Running and positional state use the separate Memory schema. GDN's internal
offset and immutable PLE convolution view come from model geometry and weights,
not addresses in this legacy state profile.
"""
import json
import math
from pathlib import Path


def gdn_layout(geometry):
    """Original session.cpp's packed recurrence followed by conv history.

    This describes one layer; the Memory schema and owner supply its actual
    storage. No address or extent is inferred from a captured allocation.
    """
    recurrence=math.prod((geometry['s'],geometry['hv'],geometry['s']))
    channels=sum((math.prod((2,geometry['s'],geometry['hk'])),geometry['zv']))
    history=math.prod((channels,geometry['conv']-1))
    return dict(conv_offset=recurrence*4,layer_bytes=sum((recurrence,history))*4)


def prepare(path):
    s = json.loads(Path(path).read_text())
    r = s['rope']
    if not s['qsa']:
        raise ValueError('Prompt-path state input differs')
    return [], dict(path=str(path), qsa_layers=len(s['qsa']), source=s['source'], execution=dict(rotary=r))
