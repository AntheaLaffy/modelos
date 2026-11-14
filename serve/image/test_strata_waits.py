"""CPU-only metadata and retained original-production witnesses."""
import ctypes as c
import json
from pathlib import Path
from tests.rust_runtime import native_library, os_library
import struct
import subprocess
import tempfile
import unittest

from serve.image.strata_waits import classify, heads, topology, PARAMETER_BASE


class StrataWaits(unittest.TestCase):
    def test_current_owner_c_integration_with_generated_graph_metadata(self):
        # Syntax only with the sole canonical kernel's existing compile flags.
        # The VFS overlay supplies freshly generated configuration, never a
        # copied source tree, another kernel build or a compiled GPU kernel.
        repo=Path(__file__).resolve().parents[2]
        build=Path('/workspaces/core/mtp-build')
        command=build/'init/modelos_role/.gpu-image.o.cmd'
        if not command.exists():
            self.skipTest('canonical kernel compiler configuration unavailable')
        inputs=json.loads((repo/'serve/image/inputs.json').read_text())
        from serve.image.strata_graphs import prepare
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);header=folder/'graph-config.h'
            report=prepare(inputs['offload_graphs'],header,programs=inputs['offload_programs'])
            self.assertGreater(sum(t['direct_waits'] for t in report['templates']),0)
            from serve.image.strata_data import prepare as prepare_data
            from serve.image.strata_programs import prepare as prepare_programs
            _,programs=prepare_programs(inputs['offload_programs'])
            data_header=folder/'strata-data.h'
            payload,data=prepare_data(inputs['offload_data'],data_header,
                programs=programs['source'],graphs=report['source'])
            self.assertGreater(data['prefill']['kernels'],0)
            # Probe the actual full producer's catalogue through its Rust ABI.
            from models.flash.test_prompt import Source
            import ctypes as c
            lib=folder/'prompt.so'
            subprocess.run(['rustc','--edition=2021','--crate-type=cdylib',
                'os/image/tests/image_host.rs','-Awarnings','-Cpanic=abort','-o',str(lib)],cwd=repo,check=True)
            native=c.CDLL(str(lib))
            native.mos_model_flash_prompt_parse.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(Source)]
            with payload.open('rb') as stream:
                stream.seek((data['tokenizer']['offset']+data['tokenizer']['bytes']+7)&~7)
                catalogue=stream.read(data['prefill']['bytes'])
            raw=c.create_string_buffer(catalogue);source=Source()
            self.assertEqual(native.mos_model_flash_prompt_parse(raw,len(catalogue),c.byref(source)),0)
            # The actual initialized Image chooses its own opaque live part.
            from models.flash.test_live import Workspace, Live
            from serve.image.test_flash_descriptor import TextSource
            native.mos_image_directory_live.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
            native.mos_model_flash_live_layout.argtypes=[c.c_void_p,c.c_uint64,c.c_uint64,c.POINTER(Workspace)]
            image=c.create_string_buffer(payload.read_bytes());part=TextSource()
            self.assertEqual(native.mos_image_directory_live(image,len(image)-1,c.byref(part)),0)
            workspace=Workspace()
            self.assertEqual(native.mos_model_flash_live_layout(c.addressof(image)+part.offset,part.bytes,131,c.byref(workspace)),0)
            self.assertEqual(part.bytes,c.sizeof(Live)+len(data['live_roles']['slots']['ranges'])*(data['live_roles']['slots']['count']+1)*8)
            live=workspace.source.contents;expected=data['live_roles']
            slots=expected['slots']
            self.assertEqual((live.slots.count,live.slots.ranges,live.slots.port_va,live.slots.port_bytes),
                (slots['count'],len(slots['ranges']),slots['port_va'],slots['port_bytes']))
            packed=c.string_at(c.addressof(image)+part.offset+live.slots.rows,part.bytes-live.slots.rows)
            self.assertEqual(packed,b''.join(struct.pack('<'+'Q'*(slots['count']+1),size,base,*dest)
                for base,size,dest in slots['ranges']))
            self.assertEqual((live.max_tokens,list(live.shape)),(expected['max_t'],list(expected['shape'])))
            from models.flash.live import NAMES
            self.assertEqual([(r.va,r.bytes) for r in live.roles],
                [(expected['roles'][name]['va'],expected['roles'][name]['bytes']) for name in NAMES])
            self.assertEqual({k:getattr(live.residency,k) for k in ('va','bytes','layers','experts')},
                {k:expected['residency'][k] for k in ('va','bytes','layers','experts')})
            plan=expected['plan']
            self.assertEqual(list(live.plan.arrays),list(plan[:8]))
            self.assertEqual((live.plan.staging,live.plan.staging_cap,live.plan.cap,live.plan.pcie_mode,
                              live.plan.cache_base,live.plan.cache_blob,live.plan.pcie_num),
                             (plan[8],plan[9],plan[10],plan[11],plan[12],plan[13],plan[14]))
            draft=expected['draft'];ports=('tokens','steps','positions','row','drafts','probabilities')
            self.assertEqual([(r.va,r.bytes) for r in live.draft.ports],[(draft[k],draft['bytes'][k]) for k in ports])
            self.assertEqual({k:getattr(live.draft,k) for k in ('context','window','heads','max_rows','max_drafts','hc','embedding')},
                             {k:draft[k] for k in ('context','window','heads','max_rows','max_drafts','hc','embedding')})
            self.assertEqual(live.draft.min_p_bits,struct.unpack('<I',struct.pack('<f',draft['min_p']))[0])
            self.assertEqual(workspace.bytes,workspace.positions+live.max_tokens*8+live.draft.max_rows*8)
            # Expert geometry and source keys are carried by this same Image,
            # independent of any generated C tier catalogue.
            from models.flash.test_tier import Source as ExpertSource
            native.mos_image_directory_experts.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
            native.mos_model_flash_expert_source.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(ExpertSource)]
            expert_part=TextSource();expert_source=ExpertSource()
            self.assertEqual(native.mos_image_directory_experts(image,len(image)-1,c.byref(expert_part)),0)
            self.assertEqual(native.mos_model_flash_expert_source(c.addressof(image)+expert_part.offset,
                             expert_part.bytes,c.byref(expert_source)),0)
            geometry=data['prefill']['weights']['geometry'];e=expert_source.image
            self.assertEqual((e.layers,e.experts),(geometry['layers'],geometry['experts']))
            from models.flash.tier import encode as encode_experts
            manifest=json.loads(Path(data['manifest']).read_text())
            objects=json.loads(Path(manifest['source_catalog']).with_name('catalog.json').read_text())['objects']
            expected_experts=encode_experts(manifest,geometry,objects)
            self.assertEqual(c.string_at(c.addressof(image)+expert_part.offset,expert_part.bytes),expected_experts)
            from models.flash.expert_cpu_test_support import check as check_cpu_admission
            cpu=check_cpu_admission(folder,lib,expected_experts)
            self.assertEqual((cpu['formats'],cpu['q2_formats'],cpu['rejected_before'],cpu['rejected_after']),
                             (geometry['layers'],9,27,0))
            self.assertTrue(cpu['immutable_source_unchanged'])
            from serve.offload.catalog import key
            self.assertEqual(c.string_at(expert_source.ple,16),key('tensor/per_layer_token_embd.weight',objects))
            for layer in range(e.layers):
                self.assertEqual((e.formats[layer].n,e.formats[layer].ff),(geometry['n'],geometry['ff']))
                for k,name in enumerate(('gate','up','down')):
                    self.assertEqual(c.string_at(expert_source.keys+layer*48+k*16,16),
                        key('tensor/blk.'+str(layer)+'.ffn_'+name+'_exps.weight',objects))
            execution=data['prefill']['state']['execution']
            rotary=execution['rotary']
            self.assertEqual({k:getattr(source.weights.state.contents.rotary,k) for k in rotary},rotary)
            self.assertEqual(source.weights.state.contents.gdn_conv_offset,execution['gdn_conv_offset'])
            self.assertEqual(source.weights.state.contents.ple_conv,execution['ple_conv'])
            self.assertEqual((source.modules,source.kernels),
                (data['prefill']['modules'],data['prefill']['kernels']))

            # Refresh the generated include wrapper when its canonical receipt
            # predates deletion of the old global source holder.
            wrapper=folder/'image-wrapper.c'
            wrapper.write_text(''.join(line for line in (build/'init/modelos_role/gpu/image.c').read_text().splitlines(True)
                if str(repo/'serve/offload/source.c') not in line))
            with payload.open('rb') as stream:
                stream.seek(data['catalog']['offset']);catalog=stream.read(data['catalog']['bytes'])
            self.assertEqual(catalog,Path(data['source_catalog']).read_bytes())
            overlay=folder/'overlay.json'
            overlay.write_text(json.dumps(dict(version=0,roots=[dict(type='file',name=str(build/'init/modelos_role/gpu'/name),**{'external-contents':str(path)}) for name,path in [('strata-graph-data.h',header),('strata-data.h',data_header),('image.c',wrapper)]])))
            from tools.compile_target import check_file
            result=check_file(repo/'serve/offload/model.c',build,overlay=overlay)
            self.assertEqual(Path(result['command_file']),command)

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

    def test_original_bank_and_all_window_publications_lower_without_gpu(self):
        repo=Path(__file__).resolve().parents[2]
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
        plain=heads(dict(directory=str(programs),wait_program=dict(module=str(original),entry=entry)));self.assertTrue(plain)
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
        class Counter(c.Structure):_fields_=[('source',c.c_uint64),('target',c.c_uint64),('bytes',c.c_uint32),('reserved',c.c_uint32)]
        class Wait(c.Structure):_fields_=[('producer',c.c_uint32),('consumer',c.c_uint32),('publication',c.c_uint32),('mode',c.c_uint32),('flag',c.c_uint64),('value',c.c_uint32),('reserved',c.c_uint32)]
        self.assertEqual(c.sizeof(Cut),24)
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            subprocess.run(['cc','-shared','-fPIC','-O1','-I',str(repo),str(repo/'serve/offload/graph-relocate.c'),'-o',str(folder/'relocate.so')],check=True)
            native_library(str(folder/'libnative.rlib'), crate_name='modelos_gpu_native')
            # A tiny host-only linkage shim, not another runtime/source tree.
            shim=repo/'serve/gpu-native/tests/support/command_link.rs'
            subprocess.run(['rustc','--edition=2021','--crate-type','cdylib',str(shim),'--extern','modelos_gpu_native='+str(folder/'libnative.rlib'),'-o',str(folder/'native.so'), '-Ldependency='+str(Path(str(folder/'libnative.rlib')).parent), '-Cpanic=abort'],check=True)
            # Execute the real owner prepare function too: moved control
            # Objects reject CPU views, while Instance flag mappings stay RAM.
            owner_source=(repo/'serve/offload/model.c').read_text()
            first=owner_source.index('static int joint_wait_prepare(')
            owner_function=owner_source[first:owner_source.index('\n}',first)+2]
            fixture=r'''
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#include "os/image/graphs.h"
#include "serve/offload/data-image.h"
#include "serve/offload/instance.h"
#define ALIGN(n,a) (((n)+(a)-1)&~((a)-1))
#define READ_ONCE(x) (x)
struct joint_owner {
 struct mos_image_graphs graphs;struct mos_data_image controls,*load_data;
 struct {struct {struct mos_strata_live_io io;struct {u32 layers;} *image;} binding;} instance;
 struct {void *cpu;u64 va;} frame,qmds;
 struct mos_strata_graph_submission *submissions;
 struct mos_native_wait_cut *wait_cuts,*wait_selected;
 u64 command_bytes,qb,release_offset,wait_offset;
};
static struct joint_owner *active;
static u64 flag_address[3];static u32 flag_word[3];static unsigned control_views;
int mos_data_image_view(const struct mos_data_image *image,u64 address,u64 bytes,struct mos_data_view *view) {
 if(image==&active->controls){control_views++;return -EINVAL;} /* already in VRAM */
 if(image!=active->load_data||bytes!=4)return -EINVAL;
 for(unsigned i=0;i<3;i++)if(address==flag_address[i]){*view=(struct mos_data_view){.cpu=flag_word+i};return 0;}
 return -EINVAL;
}
'''
            fixture+=owner_function+r'''
int owner_prepare(const struct mos_strata_frame_source *source,const struct mos_image_wait *waits,u32 count,
 const u32 *ranks,const struct mos_strata_counter_binding *counters,u32 nc,const u64 *flags) {
 struct joint_owner o={0};active=&o;control_views=0;memcpy(flag_address,flags,sizeof(flag_address));memset(flag_word,0,sizeof(flag_word));
 struct {u32 layers;} image={48};o.instance.binding.image=(void*)&image;
 o.instance.binding.io.flag=flag_word;o.instance.binding.io.a=flag_word+1;o.instance.binding.io.b=flag_word+2;
 struct mos_data_image data={0};o.load_data=&data;o.graphs.max_waits=count;
 o.qb=ALIGN((u64)source->qmd_count*512,4096);o.command_bytes=4096+(u64)count*MOS_NATIVE_WAIT_WORDS*4;
 for(u32 i=0;i<source->count;i++)o.command_bytes+=ALIGN(source->publications[i].bytes,8)+8;
 o.command_bytes=ALIGN(o.command_bytes,4096);o.release_offset=o.qb+o.command_bytes;
 o.wait_offset=(source->count+nc+2)*16;
 u64 bytes=o.release_offset+o.wait_offset+(u64)count*sizeof(struct mos_native_patchpoint)+4096;
 o.frame.cpu=calloc(1,bytes);o.frame.va=0x200000000ULL;o.qmds.va=0x100000000ULL;
 o.submissions=calloc(source->count,sizeof(*o.submissions));o.wait_cuts=calloc(count,sizeof(*o.wait_cuts));o.wait_selected=calloc(count,sizeof(*o.wait_selected));
 struct mos_strata_frame_target target={.qmds=o.frame.cpu,.commands=(u8*)o.frame.cpu+o.qb+4096,
  .releases=(u8*)o.frame.cpu+o.release_offset+16,.qmd_va=o.qmds.va,.command_va=o.frame.va+o.qb+4096,
  .release_va=o.frame.va+o.release_offset+16,.qmd_bytes=o.qb,.command_bytes=o.command_bytes-4096,
  .release_bytes=source->count*16,.channel=(void*)1,.submissions=o.submissions,.capacity=source->count};
 struct mos_image_graph graph={.source=source,.waits=waits,.wait_count=count,.ranks=ranks};
 int rc=mos_strata_frame_prepare_counters(source,&target,counters,nc);
 if(!rc)rc=joint_wait_prepare(&o,&graph);if(!rc&&control_views)rc=-117;
 free(o.wait_selected);free(o.wait_cuts);free(o.submissions);free(o.frame.cpu);active=NULL;return rc;
}
'''
            (folder/'owner.c').write_text(fixture)
            subprocess.run(['cc','-shared','-fPIC','-O1','-I',str(repo),str(folder/'owner.c'),
                str(repo/'serve/offload/graph-relocate.c'),str(folder/'native.so'),'-Wl,-rpath,'+str(folder),'-o',str(folder/'owner.so')],check=True)
            owner=c.CDLL(str(folder/'owner.so'))
            owner.owner_prepare.argtypes=[c.POINTER(Source),c.POINTER(Wait),c.c_uint32,c.POINTER(c.c_uint32),c.POINTER(Counter),c.c_uint32,c.POINTER(c.c_uint64)]
            relocate=c.CDLL(str(folder/'relocate.so'));native=c.CDLL(str(folder/'native.so'))
            # A distinct symbol prevents stale C objects from silently using
            # the former ABI which did not take a rank certificate.
            self.assertFalse(hasattr(native,'mos_native_wait_chain'))
            relocate.mos_strata_frame_prepare_counters.argtypes=[c.POINTER(Source),c.POINTER(Target),c.POINTER(Counter),c.c_uint32]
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
                # Serving relocates independent MODEL releases as well as
                # QMDs. Exercise that real path before native wait lowering.
                extents={}
                for _,words in qrows:
                    for k,low in enumerate((15,24,28)):
                        control=words[9+k//2]>>(16*(k%2))
                        if control&1:
                            address=words[low]|((words[low+1]&0x1ffffff)<<32)
                            width={0:16,1:4,2:8}[(control>>1)&3]
                            extents[address]=max(extents.get(address,0),width)
                counters=(Counter*len(extents))(*(Counter(address,0x500000000+n*16,width,0)
                                                for n,(address,width) in enumerate(sorted(extents.items()))))
                self.assertEqual(relocate.mos_strata_frame_prepare_counters(c.byref(source),c.byref(target),counters,len(counters)),0)
                admitted=(Wait*len(cuts))()
                flags=set()
                for i,(producer,consumer,pub,parameters,mode) in enumerate(cuts):
                    flag,value=read_parameters(parameters);flags.add(flag)
                    admitted[i]=Wait(producer,consumer,pub,mode,flag,value,0)
                self.assertEqual(len(flags),3)
                self.assertEqual(owner.owner_prepare(c.byref(source),admitted,len(admitted),rank_array,
                    counters,len(counters),(c.c_uint64*3)(*sorted(flags))),0,template['name'])
                for pub in range(len(pubs)):
                    selected=[r for r in cuts if r[2]==pub]
                    if not selected:continue
                    operands=(Cut*len(selected))()
                    for i,(producer,consumer,_,parameters,mode) in enumerate(selected):
                        flag,value=read_parameters(parameters);self.assertTrue(0<value<=48)
                        operands[i]=Cut(producer,consumer,flag,value,mode)
                    used=sub[pub].words;original_words=struct.unpack('<%dI'%used,c.string_at(c.addressof(cmd)+sub[pub].push-target.command_va,used*4))
                    push=(c.c_uint32*(used+34*len(selected)))();push[:used]=original_words
                    signals=(c.c_uint64*(4*len(selected)))();out=c.c_size_t(999)
                    before=bytes(q)
                    status=native.mos_native_wait_chain_ranked(q,count,target.qmd_va,push,used,len(push),signals,c.sizeof(signals),0x400000000+pub*0x100000,rank_array,operands,len(selected),c.byref(out))
                    self.assertEqual(status,0,(template['name'],pub,len(selected)))
                    expected_prefix=list(original_words[:-5])
                    for _,consumer,_,_,mode in selected:
                        if mode!=1:continue
                        first_arrival=[0x200120ad,(target.qmd_va+consumer*512)>>8,0x200120b0,7]
                        matches=[i for i in range(len(expected_prefix)-3) if expected_prefix[i:i+4]==first_arrival]
                        self.assertEqual(len(matches),1)
                        expected_prefix[matches[0]:matches[0]+4]=[0]*4
                    self.assertEqual(out.value,len(push));self.assertEqual(list(push[:used-5]),expected_prefix);self.assertEqual(list(push[-5:]),list(original_words[-5:]))
                    after=bytes(q)
                    for cut_index,(_,consumer,_,_,_) in enumerate(selected):
                        self.assertEqual(before[consumer*512:(consumer+1)*512],after[consumer*512:(consumer+1)*512])
                        edge=struct.unpack_from('<I',before,consumer*512+10*4)[0]
                        successor=struct.unpack_from('<I',before,consumer*512+12*4)[0]
                        root=used-5+cut_index*34+26
                        self.assertEqual(push[root+5],successor)
                        self.assertEqual(push[root+7],7 if (edge>>17)&7==4 else 9)
                        self.assertNotEqual(push[root+5],(target.qmd_va+consumer*512)>>8)
                    total+=len(selected)
                print('ORIGINAL_WAIT_TEMPLATE_HOST_PASS',template['name'],'cuts',len(cuts),'publications',len(pubs),flush=True)
            self.assertGreater(total,0)
