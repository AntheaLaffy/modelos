#!/usr/bin/env python3
"""Milestone regression: a terminal SSE event must not release its owner's ID.

Run against the actual production tokenizer/Wasm C library, with one slot.
The interleaving reproduces a second HTTP owner arriving between terminal
serialization and the first owner's final network write/cleanup.
"""
import argparse,ctypes,json,os,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('library',type=Path);p.add_argument('tokenizer',type=Path)
a=p.parse_args();lib=ctypes.CDLL(str(a.library.resolve()))
Fill=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
@Fill
def entropy(destination,size):ctypes.memmove(destination,os.urandom(size),size);return 0
lib.mos_text_set_entropy.argtypes=[Fill];lib.mos_text_set_entropy(entropy)
lib.mos_text_init.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
asset=a.tokenizer.read_bytes();assert lib.mos_text_init(asset,len(asset),1)==0
lib.mos_text_http_open.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_event.argtypes=[ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p,ctypes.c_size_t]
wire=ctypes.create_string_buffer(1<<20);event=ctypes.create_string_buffer(1<<16)
body=json.dumps(dict(text='A short request',stream=True,sampling_params=dict(max_new_tokens=1))).encode()
def open_request():return lib.mos_text_http_open(body,len(body),wire,len(wire))
assert open_request()>0;owner=struct.unpack_from('<I',wire.raw,16)[0]
assert lib.mos_text_http_event(owner,16,264,event,len(event))>0
assert lib.mos_text_http_event(owner,17,0,event,len(event))>0
assert open_request()<0,'Terminal publication released the old owner before HTTP cleanup'
lib.mos_text_http_drop(owner)
assert open_request()>0
assert lib.mos_text_http_event(owner,16,264,event,len(event))>0
payload=json.loads(event.raw.split(b'data: ',1)[1].split(b'\n\n',1)[0])
assert payload['output_ids']==[264],'New owner was damaged by previous cleanup'
lib.mos_text_http_drop(owner)
print('HTTP_OWNER_LIFETIME_PASS terminal publication, deferred cleanup, ID reuse')
