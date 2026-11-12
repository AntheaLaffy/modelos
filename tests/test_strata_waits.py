"""CPU-only metadata and retained original-production witnesses."""
import ctypes as c
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import time
import unittest

from serve.image.strata_waits import classify, heads, topology, PLAIN_SHA, PARAMETER_BASE


class StrataWaits(unittest.TestCase):
    def test_current_owner_c_integration_with_generated_graph_metadata(self):
        # Syntax only with the sole canonical kernel's existing compile flags.
        # The VFS overlay supplies freshly generated configuration, never a
        # copied source tree, another kernel build or a compiled GPU kernel.
        repo=Path(__file__).resolve().parents[1]
        build=Path('/workspaces/core/mtp-build')
        command=build/'init/modelos_role/.gpu-image.o.cmd'
        compiler=Path('/workspaces/modelos/toolchain/usr/lib/llvm-19/bin/clang')
        if not command.exists() or not compiler.exists():
            self.skipTest('canonical kernel compiler configuration unavailable')
        inputs=json.loads((repo/'serve/image/inputs.json').read_text())
        from serve.image.strata_graphs import prepare
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);header=folder/'graph-config.h'
            report=prepare(inputs['offload_graphs'],header,programs=inputs['offload_programs'])
            self.assertGreater(sum(t['direct_waits'] for t in report['templates']),0)
            overlay=folder/'overlay.json'
            overlay.write_text(json.dumps(dict(version=0,roots=[dict(type='file',name=str(build/'init/modelos_role/gpu/strata-graph-data.h'),**{'external-contents':str(header)})])))
            original=shlex.split(command.read_text().splitlines()[0].split(':=',1)[1])
            args=[];skip=False
            for arg in original[1:]:
                if skip:skip=False;continue
                if arg=='-o':skip=True;continue
                if arg=='-c' or arg.startswith('-Wp,-MMD,') or arg in ('-flto=thin','-fsplit-lto-unit'):continue
                args.append(arg)
            subprocess.run([str(compiler),*args,'-fsyntax-only','-ivfsoverlay',str(overlay)],cwd=build,check=True)

    def test_metadata_rejects_join_and_cross_publication_ancestry(self):
        q=[]
        for i in range(3):
            words=[0]*96;words[14]=5<<20
            if i<2:words[10]=1<<16|1<<17;words[12]=(0x1000+(i+1)*512)>>8
            q.append((0x1000+i*512,words))
        q[1][1][32]=0x100000>>4;q[1][1][42]=0x10000>>6;q[1][1][58]=1
        publication=struct.pack('<9I',0x200120ad,0x10,0x200120b0,7,0x200426c0,0,0x9000,1,4)
        self.assertEqual(classify(q,[publication],{0x100000}),[(0,1,0,0x10000+PARAMETER_BASE,0)])
        self.assertEqual(classify(q,[publication,publication],{0x100000}),[])
        root_wait=bytearray(publication);struct.pack_into('<I',root_wait,4,0x12)
        self.assertEqual(classify(q,[publication,bytes(root_wait)],{0x100000}),[])
        q[1][1][4]=2
        self.assertEqual(classify(q,[publication],{0x100000}),[])
        q[1][1][4]=0;q[0][1][10]=1<<16|4<<17
        self.assertEqual(classify(q,[publication],{0x100000}),[])
        q[1][1][4]=2;q[1][1][6]=2
        joined=publication[:16]+struct.pack('<4I',0x200120ad,0x12,0x200120b0,7)+publication[16:]
        self.assertEqual(classify(q,[joined],{0x100000}),[(0,1,0,0x10000+PARAMETER_BASE,1)])
        duplicate=joined[:32]+joined[16:32]+joined[32:]
        self.assertEqual(classify(q,[duplicate],{0x100000}),[])
        q[2][1][10]=1<<16|1<<17;q[2][1][12]=0x1000>>8
        with self.assertRaisesRegex(ValueError,'Cyclic'):
            topology(q)
        self.assertEqual(classify(q,[joined],{0x100000}),[])

    def test_policy_is_peer_aware_and_has_an_explicit_spin_control(self):
        code='''#include <stdbool.h>
#include "serve/memory/policy.h"
#include <assert.h>
int main(void){struct mos_policy_table t={0};
assert(!mos_policy_device_wait(&t,false));assert(mos_policy_device_wait(&t,true));
t.device_wait_mode=1;assert(!mos_policy_device_wait(&t,false));assert(!mos_policy_device_wait(&t,true));
t.device_wait_mode=2;assert(mos_policy_device_wait(&t,false));assert(mos_policy_device_wait(&t,true));}
'''
        with tempfile.TemporaryDirectory() as folder:
            exe=Path(folder)/'policy'
            subprocess.run(['cc','-std=gnu11','-Werror','-I','.', '-x','c','-','-o',str(exe)],input=code,text=True,check=True)
            subprocess.run([str(exe)],check=True)

    def test_original_bank_and_all_window_publications_lower_without_gpu(self):
        repo=Path(__file__).resolve().parents[1]
        root=Path('/workspaces/core/mtp-family/family2/graphs')
        programs=Path('/workspaces/core/mtp-family/family/programs')
        controls=Path('/workspaces/core/mtp-family/family2/controls')
        original=Path('/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels/module-352-88.cubin')
        if not all(p.exists() for p in (root/'image.json',programs/'image.json',controls/'image.json',original)):
            self.skipTest('retained production witnesses unavailable')
        from serve.kernels import inventory
        sections,_=inventory.elf_sections(original)
        entry=next(k[6:] for k in sections if k.startswith('.text.') and 'wait_flag_ge_kernelEPVKjj' in k)
        self.assertEqual(inventory.parameter_layout(sections,entry),[(0,0,8),(1,8,4)])
        self.assertEqual(sections['.nv.constant0.'+entry]['bytes']-12,PARAMETER_BASE)
        self.assertEqual(hashlib.sha256(sections['.text.'+entry]['data']).hexdigest(),PLAIN_SHA)
        plain=heads(dict(directory=str(programs)));self.assertTrue(plain)
        manifest=json.loads((root/'image.json').read_text());blob=(root/manifest['payload']).read_bytes()
        cm=json.loads((controls/'image.json').read_text());cb=(controls/cm['payload']).read_bytes()
        mappings=[];offset=0
        for bank in cm['objects']:
            for alias in bank['aliases']:mappings.append((alias['va'],bank['bytes'],offset))
            offset+=bank['bytes']
        def read_parameters(address):
            for start,size,offset in mappings:
                if start<=address and address+12<=start+size:
                    return struct.unpack_from('<QI',cb,offset+address-start)
            raise AssertionError('unmapped original parameter block')
        class Qmd(c.Structure):_fields_=[('address',c.c_uint64),('words',c.c_uint32*96)]
        class Push(c.Structure):_fields_=[('push',c.c_void_p),('completion',c.c_uint64),('bytes',c.c_uint32),('value',c.c_uint32)]
        class Source(c.Structure):_fields_=[('qmds',c.POINTER(Qmd)),('publications',c.POINTER(Push)),('qmd_count',c.c_uint32),('count',c.c_uint32)]
        class Submission(c.Structure):_fields_=[('channel',c.c_void_p),('push',c.c_uint64),('words',c.c_uint32),('release',c.c_void_p),('value',c.c_uint32),('work',c.c_uint32)]
        class Target(c.Structure):_fields_=[('qmds',c.c_void_p),('commands',c.c_void_p),('releases',c.c_void_p),('qmd_va',c.c_uint64),('command_va',c.c_uint64),('release_va',c.c_uint64),('qmd_bytes',c.c_uint64),('command_bytes',c.c_uint64),('release_bytes',c.c_uint64),('channel',c.c_void_p),('submissions',c.POINTER(Submission)),('capacity',c.c_uint32)]
        class Cut(c.Structure):_fields_=[('producer',c.c_uint32),('consumer',c.c_uint32),('flag',c.c_uint64),('value',c.c_uint32),('mode',c.c_uint32)]
        self.assertEqual(c.sizeof(Cut),24)
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            subprocess.run(['cc','-shared','-fPIC','-O1','-I',str(repo),str(repo/'serve/offload/graph-relocate.c'),'-o',str(folder/'relocate.so')],check=True)
            subprocess.run(['rustc','--edition=2021','--crate-name','modelos_gpu_native','--crate-type','rlib',str(repo/'serve/gpu-native/src/lib.rs'),'-O','-o',str(folder/'libnative.rlib')],check=True)
            # A tiny host-only linkage shim, not another runtime/source tree.
            shim=folder/'shim.rs';shim.write_text('extern crate modelos_gpu_native;\n#[no_mangle] pub extern "C" fn retain_wait_api()->usize {modelos_gpu_native::ffi::mos_native_wait_chain_ranked as *const () as usize}\n')
            subprocess.run(['rustc','--edition=2021','--crate-type','cdylib',str(shim),'--extern','modelos_gpu_native='+str(folder/'libnative.rlib'),'-o',str(folder/'native.so')],check=True)
            relocate=c.CDLL(str(folder/'relocate.so'));native=c.CDLL(str(folder/'native.so'))
            # A distinct symbol prevents stale C objects from silently using
            # the former ABI which did not take a rank certificate.
            self.assertFalse(hasattr(native,'mos_native_wait_chain'))
            relocate.mos_strata_frame_prepare.argtypes=[c.POINTER(Source),c.POINTER(Target)]
            native.mos_native_wait_chain_ranked.argtypes=[c.c_void_p,c.c_uint32,c.c_uint64,c.c_void_p,c.c_size_t,c.c_size_t,c.c_void_p,c.c_size_t,c.c_uint64,c.POINTER(c.c_uint32),c.POINTER(Cut),c.c_size_t,c.POINTER(c.c_size_t)]
            total=0
            for template in manifest['templates']:
                if template['kind'] not in ('window','window-slots'):continue
                count=template['qmds'];qrows=[];qarray=(Qmd*count)()
                for i in range(count):
                    address,*words=struct.unpack_from('<Q96I',blob,template['qmd_offset']+392*i)
                    qrows.append((address,words));qarray[i].address=address;qarray[i].words[:]=words
                pubs=[p for p in template['publications'] if p['work']]
                blocks=[b''.join(blob[e['source_offset']:e['source_offset']+e['bytes']]for e in p['push'])for p in pubs]
                cuts=classify(qrows,blocks,plain)
                _,ranks=topology(qrows);rank_array=(c.c_uint32*count)(*ranks)
                self.assertTrue(cuts,template['name'])
                self.assertEqual(len(cuts),144)
                expected_joins={'window-8':5,'window-6':4,'window-8-g4x1':5,'window-1':2}
                self.assertEqual(sum(cut[4]==1 for cut in cuts),expected_joins[template['name']])
                pusharray=(Push*len(pubs))();keep=[]
                for i,(pub,block) in enumerate(zip(pubs,blocks)):
                    buf=c.create_string_buffer(block);keep.append(buf)
                    pusharray[i]=Push(c.addressof(buf),pub['completion']['va'],len(block),pub['completion']['expected'])
                source=Source(qarray,pusharray,count,len(pubs));q=(c.c_uint64*(count*64))();cmd=(c.c_uint32*(sum(len(b) for b in blocks)//4+len(pubs)*2))();release=(c.c_uint64*(len(pubs)*2))();sub=(Submission*len(pubs))()
                target=Target(c.addressof(q),c.addressof(cmd),c.addressof(release),0x100000000,0x200000000,0x300000000,c.sizeof(q),c.sizeof(cmd),c.sizeof(release),1,sub,len(pubs))
                self.assertEqual(relocate.mos_strata_frame_prepare(c.byref(source),c.byref(target)),0)
                for pub in range(len(pubs)):
                    selected=[r for r in cuts if r[2]==pub]
                    if not selected:continue
                    operands=(Cut*len(selected))()
                    for i,(producer,consumer,_,parameters,mode) in enumerate(selected):
                        flag,value=read_parameters(parameters);self.assertTrue(0<value<=48)
                        operands[i]=Cut(producer,consumer,flag,value,mode)
                    used=sub[pub].words;original_words=struct.unpack('<%dI'%used,c.string_at(c.addressof(cmd)+sub[pub].push-target.command_va,used*4))
                    push=(c.c_uint32*(used+20*len(selected)))();push[:used]=original_words
                    signals=(c.c_uint64*(2*len(selected)))();out=c.c_size_t(999)
                    before=bytes(q)
                    started=time.perf_counter_ns()
                    status=native.mos_native_wait_chain_ranked(q,count,target.qmd_va,push,used,len(push),signals,c.sizeof(signals),0x400000000+pub*0x100000,rank_array,operands,len(selected),c.byref(out))
                    elapsed=time.perf_counter_ns()-started
                    self.assertEqual(status,0,(template['name'],pub,len(selected)))
                    print('ORIGINAL_WAIT_HOST_PREPARE_NS',template['name'],pub,elapsed,flush=True)
                    self.assertEqual(out.value,len(push));self.assertEqual(list(push[:used-5]),list(original_words[:-5]));self.assertEqual(list(push[-5:]),list(original_words[-5:]))
                    after=bytes(q)
                    for _,consumer,_,_,_ in selected:self.assertEqual(before[consumer*512:(consumer+1)*512],after[consumer*512:(consumer+1)*512])
                    total+=len(selected)
                print('ORIGINAL_WAIT_TEMPLATE_HOST_PASS',template['name'],'cuts',len(cuts),'publications',len(pubs),flush=True)
            self.assertGreater(total,0)
