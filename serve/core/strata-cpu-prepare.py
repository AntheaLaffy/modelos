#!/usr/bin/env python3
"""Prepare a component CRC gate, never a serving/token or OS speed result."""
import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import zlib

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bank-trace',type=Path,help='qualified CPU file-reference capture, not a full GPU image')
a=parser.parse_args()
repo=Path(__file__).resolve().parents[2]
state=Path('/workspaces/build/core-strata')
out=state/'cpu-production'
disk=Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw')
assert disk.with_name('READY').exists()
with (state/'cpu-build.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    env=dict(os.environ,LD_LIBRARY_PATH=str(state/'tools/usr/lib/x86_64-linux-gnu')+':/workspaces/modelos/baselines/stock-root/usr/lib/x86_64-linux-gnu')
    debugfs=state/'tools/usr/sbin/debugfs'
    layout=subprocess.check_output([str(debugfs),'-R','cat /pack/native_experts.txt',str(disk)],env=env,stderr=subprocess.DEVNULL,text=True)
    row=next(x for x in layout.splitlines() if x and not x.startswith('#')).split()
    assert row==['0','40','40','0','2764816'],row
    geometry=(Path('/workspaces/modelos/baselines/strata/include/strata/kernels/cpu/expert.hpp')).read_text()
    h=int(re.search(r'constexpr int H = (\d+)',geometry)[1])
    ff=int(re.search(r'constexpr int FF = (\d+)',geometry)[1])
    stat=subprocess.check_output([str(debugfs),'-R','stat /pack/experts.bin',str(disk)],env=env,stderr=subprocess.DEVNULL,text=True)
    extent=re.search(r'\(0-(\d+)\):(\d+)-(\d+)',stat)
    assert extent and (int(extent[1])+1)*4096>=int(row[4]),'first expert must fit the first extent'
    sector=int(extent[2])*8
    gu=h//64*36;down=ff//64*36;up=gu*ff;do=up*2;tail=do+down*h
    assert tail+16==int(row[4])
    fields=[h,ff,40,40,gu,down,up,do,tail,tail+16,h//32*34,ff//32*34,0,0]
    rng=random.Random(20261104)
    raw=struct.pack('<'+str(h)+'f',*(rng.gauss(0,.1) for _ in range(h)))
    bits=struct.unpack('<'+str(h)+'I',raw)
    header='#define MOS_PROBE_SECTOR '+str(sector)+'ULL\n'
    header+='static const struct mos_strata_expert_format mos_probe_format = {'+','.join(map(str,fields))+'};\n'
    header+='static const mos_u32 mos_probe_input[] __attribute__((aligned(64))) = {'+','.join(hex(x) for x in bits)+'};\n'
    spec=importlib.util.spec_from_file_location('strata_extents',repo/'serve/core/strata-extents.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    image=module.file_extents(stat,4096)
    header+='#ifdef __KERNEL__\n#include "strata-image.h"\n'
    header+='static const struct mos_strata_extent mos_probe_extents[] = {\n'
    for e in image['extents']:
        header+='{'+','.join(str(e[k])+'ULL' for k in ('offset','sector','bytes'))+'},\n'
    header+='};\nstatic const struct mos_strata_file mos_probe_file = {'+str(image['bytes'])+'ULL,mos_probe_extents,'+str(len(image['extents']))+'};\n#endif\n'
    if a.bank_trace:
        assert a.bank_trace.resolve().is_relative_to('/workspaces')
        frame=struct.Struct('<IIQQQQqII');files={};banks={}
        with a.bank_trace.open('rb') as trace:
            while raw_header:=trace.read(frame.size):
                assert len(raw_header)==frame.size
                magic,kind,seq,address,identity,offset,result,error,length=frame.unpack(raw_header)
                payload=trace.read(length);assert len(payload)==length
                if kind==46:files[address]=(payload.decode(),identity)
                if kind==47:
                    position,checksum=struct.unpack('<QQ',payload)
                    assert not error
                    banks.setdefault(identity,{})[offset]=(result,position,checksum)
        eligible=[]
        for bank,pages in banks.items():
            if all(files[fid]==(str(disk),disk.stat().st_size) for fid,_,_ in pages.values()):
                eligible.append(pages)
        assert len(eligible)==1,'component gate needs one bank backed by the existing raw image'
        pages=eligible[0];end=0
        header=header.replace('#endif\n','')
        header+='static const struct mos_strata_bank_ref mos_probe_refs[] = {\n'
        for offset,(fid,position,checksum) in sorted(pages.items()):
            assert offset==end
            header+='{1,4096,'+str(position)+'ULL,'+str(offset)+'ULL,'+hex(checksum)+'ULL},\n'
            end+=4096
        assert f'2764816'==row[4] and int(row[4])<=end<=32<<20
        header+='};\n#define MOS_PROBE_BANK_BYTES '+str(end)+'UL\n'
        header+='static const struct mos_strata_extent mos_probe_raw_extent[] = {{0,0,'+str(disk.stat().st_size)+'ULL}};\n'
        header+='static const struct mos_strata_file mos_probe_registry[] = {{'+str(disk.stat().st_size)+'ULL,mos_probe_raw_extent,1}};\n#endif\n'
    path=out/'cpu-probe-data.h';path.write_text(header)
    subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(repo/'serve/core'),'-I'+str(out),
        str(repo/'serve/core/strata-cpu-control.cpp'),str(out/'production.o'),'-o',str(out/'control')],check=True)
    subprocess.run([str(out/'control'),str(disk),str(out/'reference-output.bin')],check=True)
    result=(out/'reference-output.bin').read_bytes()
    assert len(result)==h*4 and all(math.isfinite(x) for x in struct.unpack('<'+str(h)+'f',result))
    crc=zlib.crc32(result)
    path.write_text(header+'#define MOS_PROBE_OUTPUT_CRC '+hex(crc)+'U\n')
    (out/'component.json').write_text(json.dumps(dict(format=fields,sector=sector,expected_crc=crc,
        boundary='Linux host functional control, identical production object; one real expert, one synthetic f32 activation; no TCP/GPU/token gate'),indent=2)+'\n')
    print('STRATA_CPU_COMPONENT_PREPARED',out,flush=True)
