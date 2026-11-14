"""Real Flash encoder -> Rust catalogue ABI, without submitting device work."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from models.flash.prompt import encode, HEADER
from models.flash.weights import encode as encode_weights, GEOMETRY, ROLES, GLOBALS, BINDING_HEADER

class Geometry(c.Structure):
    _fields_=[(name,c.c_uint32) for name,_ in GEOMETRY]+[
        ('eps',c.c_float),('rope_base',c.c_float),('ple_scale',c.c_uint32),('attn_scale',c.c_uint32)]
class Weight(c.Structure):
    _fields_=[('data',c.c_uint64),('native',c.c_uint64)]+[(name,c.c_uint32) for name in ('ne0','ne1','kind','reserved')]
class Rotary(c.Structure):
    _fields_=[(name,c.c_uint32) for name in ('theta_scale','freq_scale','corr_low','corr_high',
        'ext_factor','attn_factor','max_pos','reserved')]+[(name,c.c_uint64) for name in ('mrope','cos','sin')]

def rotary_data(width):
    return dict(theta_scale=0x3f1a1b1c,freq_scale=0x3f800000,corr_low=0,corr_high=0,
                ext_factor=0,attn_factor=0x3f800000,max_pos=width*256,
                mrope=0,cos=0x400000+width*4096,sin=0x500000+width*4096)

class StateOperands(c.Structure):
    _fields_=[('rotary',Rotary),('gdn_conv_offset',c.c_uint64),('ple_conv',c.c_uint64)]

def state_data(width):
    return dict(rotary=rotary_data(width),gdn_conv_offset=1024+width*16,ple_conv=0x600000+width*4096)

class Weights(c.Structure):
    _fields_=[('geometry',c.POINTER(Geometry)),('tensor',c.POINTER(Weight)),('global_',c.POINTER(Weight)),
        ('source',c.c_void_p),('blocks',c.c_void_p),('state',c.POINTER(StateOperands)),('sources',c.c_uint32),('block_count',c.c_uint32)]

def weight_data(layers,width):
    geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
    geometry.update(layers=layers,n=width,head_dim=32,rope_dims=16,experts=4,top_k=2)
    tensors=[[None]*len(ROLES) for _ in range(layers)]
    tensors[0][0]=(0x2000,0,width,1,0)
    return encode_weights(tensors,[(0x1000,0,width,512,0)]*len(GLOBALS),
        [(0,1,bytes(range(16)))],geometry,eps=1e-6,rope_base=1e6,
        ple_scale=0x3d000000,attn_scale=0x3d3504f3,blocks=[(0,1,4),(12,256,144)],execution=state_data(width))


class Source(c.Structure):
    _fields_=[('raw',c.c_void_p),('bytes',c.c_uint64),
        ('module',c.c_void_p),('entry',c.c_void_p),('mmq',c.c_void_p),('quantize',c.c_void_p)]+[
        (name,c.c_uint32) for name in ('modules','kernels','mmq_rows','quantize_rows','nv_module','nv_asm','chunk','flags')]+[('weights',Weights)]
class Entry(c.Structure):
    _fields_=[('module',c.c_uint32),('reserved',c.c_uint32),('name',c.c_char_p)]

class Layout(c.Structure):
    _fields_=[(k,c.c_uint64) for k in ('bytes','module_va','module_offset','entries','kernels','template_offset','tokens','share_cpu_ns','share_gpu_ns','share_cpu_n','share_gpu_n','share_take')]
class Bound(c.Structure):
    _fields_=[(k,c.c_void_p) for k in ('module_va','module_offset','entries','kernels','template_offset','tokens','share_cpu_ns','share_gpu_ns','share_cpu_n','share_gpu_n','share_take')]

class Prompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        so=Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib','models/flash/mod.rs',
            '-Awarnings','-Cpanic=abort','-o',str(so)],check=True)
        cls.lib=c.CDLL(str(so))
        cls.lib.mos_model_flash_prompt_parse.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(Source)]
        cls.lib.mos_model_flash_prompt_layout.argtypes=[c.POINTER(Source),c.c_uint32,c.c_uint32,c.POINTER(Layout)]
        cls.lib.mos_model_flash_prompt_bind.argtypes=[c.POINTER(Source),c.c_uint32,c.c_uint32,c.c_void_p,c.c_uint64,c.POINTER(Bound)]
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
    def data(self,chunk=128,extra=False):
        modules=[b'original-module-one',b'original-module-two']
        entries=[(0,'base'),(0xffffffff,None),(1,'mmq'),(1,'fixup'),(0,'quantize')]
        if extra:modules.append(b'original-module-three');entries.append((2,'other'))
        return encode(modules,entries,[(42,0,64,128,256,1,16384,0,2,3)],[(4,4)],
            nv_module=0,nv_asm=1,chunk=chunk,parallel=False,weights=weight_data(3 if extra else 2,64 if extra else 32))
    def test_two_catalogues_bind_their_own_counts_names_and_bytes(self):
        self.assertEqual(HEADER.size,96)
        self.assertEqual(c.sizeof(Source),136)
        self.assertEqual(c.sizeof(Rotary),56)
        self.assertEqual(c.sizeof(StateOperands),72)
        self.assertEqual(c.sizeof(Weights),56)
        self.assertEqual(c.sizeof(Entry),16)
        for chunk,extra in ((128,False),(2048,True)):
            data=self.data(chunk,extra);raw=c.create_string_buffer(data);out=Source()
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(out)),0)
            self.assertEqual((out.chunk,out.modules,out.kernels),(chunk,3 if extra else 2,6 if extra else 5))
            layout,backing,base,bound=self.bind(out)
            self.assertEqual(layout.kernels%128,0)
            self.assertLessEqual(layout.tokens+chunk*4,layout.bytes)
            entries=c.cast(bound.entries,c.POINTER(Entry))
            for index,name in ((0,b'base'),(1,None),(2,b'mmq')):
                self.assertEqual(entries[index].name,name)
            self.assertEqual(bound.tokens,base+layout.tokens)
            self.assertEqual(out.weights.geometry.contents.layers,3 if extra else 2)
            self.assertEqual(out.weights.geometry.contents.n,64 if extra else 32)
            self.assertEqual(out.weights.tensor[0].data,0x2000)
            self.assertEqual(out.weights.global_[0].ne1,512)
            rotary=out.weights.state.contents.rotary
            for name,value in rotary_data(64 if extra else 32).items():
                self.assertEqual(getattr(rotary,name),value)
            self.assertEqual(c.string_at(out.weights.source+8,16),bytes(range(16)))
            for field,width in [('share_cpu_ns',8),('share_gpu_ns',8),('share_cpu_n',4),('share_gpu_n',4),('share_take',2)]:
                self.assertEqual(getattr(bound,field),base+getattr(layout,field))
                self.assertEqual(c.string_at(getattr(bound,field),out.weights.geometry.contents.layers*width),
                                 bytes(out.weights.geometry.contents.layers*width))

            for i in range(out.modules):
                offset,size=struct.unpack_from('<QQ',data,HEADER.size+i*16)
                self.assertEqual(c.string_at(out.raw+offset,size),data[offset:offset+size])
    def bind(self,source):
        layout=Layout()
        self.assertEqual(self.lib.mos_model_flash_prompt_layout(c.byref(source),512,128,c.byref(layout)),0)
        backing=c.create_string_buffer(layout.bytes+4095)
        base=(c.addressof(backing)+4095)&~4095
        c.memset(base,0xa5,layout.bytes)
        bound=Bound()
        self.assertEqual(self.lib.mos_model_flash_prompt_bind(c.byref(source),512,128,base,layout.bytes,c.byref(bound)),0)
        return layout,backing,base,bound
    def test_workspace_abi_capacity_and_alignment_preserve_outputs(self):
        data=self.data();raw=c.create_string_buffer(data);source=Source()
        self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(source)),0)
        self.assertEqual(c.sizeof(Layout),96)
        self.assertEqual(c.sizeof(Bound),88)
        layout,backing,base,bound=self.bind(source)
        spans=[(layout.module_va,source.modules*8),(layout.module_offset,source.modules*8),
            (layout.entries,source.kernels*c.sizeof(Entry)),(layout.kernels,source.kernels*512),
            (layout.template_offset,source.kernels*8),(layout.tokens,source.chunk*4)]
        spans += [(getattr(layout,name),source.weights.geometry.contents.layers*width)
            for name,width in [('share_cpu_ns',8),('share_gpu_ns',8),('share_cpu_n',4),('share_gpu_n',4),('share_take',2)]]

        for (at,size),(next_at,_) in zip(spans,spans[1:]):
            self.assertLessEqual(at+size,next_at)
        for stride,alignment in [(0,8),(512,0),(512,3),(513,8),(8192,8192)]:
            failed=Layout();failed.bytes=91
            self.assertEqual(self.lib.mos_model_flash_prompt_layout(c.byref(source),stride,alignment,c.byref(failed)),-22)
            self.assertEqual(failed.bytes,91)
        for pointer,capacity in [(base+1,layout.bytes),(base,layout.bytes-1)]:
            failed=Bound();failed.entries=91
            self.assertEqual(self.lib.mos_model_flash_prompt_bind(c.byref(source),512,128,pointer,capacity,c.byref(failed)),-22)
            self.assertEqual(failed.entries,91)
    def test_bad_extents_roles_and_rows_preserve_output(self):
        data=self.data()
        header=HEADER.unpack_from(data)
        for at,value in ((8,1),(12,79),(24,0xffffffff),(28,0xffffffff),(40,0),
                (60,len(data)+8),(64,2),(76,2),(HEADER.size,0xffffffff),
                (header[9]+4,0xffffffff),(header[10]+32,1)):
            damaged=bytearray(data);struct.pack_into('<I',damaged,at,value)
            raw=c.create_string_buffer(bytes(damaged));out=Source();out.chunk=91
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(out)),-22,(at,value))
            self.assertEqual(out.chunk,91)
        raw=c.create_string_buffer(data)
        out=Source();out.chunk=91
        self.assertEqual(self.lib.mos_model_flash_prompt_parse(c.addressof(raw)+1,len(data)-1,c.byref(out)),-22)
        self.assertEqual(out.chunk,91)

    def test_weight_geometry_tables_are_checked_before_publication(self):
        data=self.data();head=HEADER.unpack_from(data);weight_at=head[-2]
        weights=BINDING_HEADER.unpack_from(data,weight_at)
        for offset,value in [(8,1),(weight_at+8,2),(weight_at+24,0xffffffff),
                (weight_at+28,len(ROLES)+1),(weight_at+32,0),(weight_at+40,0),
                (weight_at+44,1),(weight_at+68,weights[-1]+8),
                (weight_at+weights[-1]+24,0),(weight_at+weights[-1]+28,1),
                (weight_at+weights[-1]+56,0),(weight_at+weights[-1]+64,1),
                (weight_at+weights[10],3),
                (weight_at+weights[10]+len(GEOMETRY)*4,0x7f800001),
                (weight_at+weights[11]+28,1)]:
            broken=bytearray(data);struct.pack_into('<I',broken,offset,value)
            raw=c.create_string_buffer(bytes(broken));out=Source();out.chunk=91
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(broken),c.byref(out)),-22,(offset,value))
            self.assertEqual(out.chunk,91)
        for version in (1,2,3,4):
            broken=bytearray(data);struct.pack_into('<I',broken,8,version)
            raw=c.create_string_buffer(bytes(broken));out=Source();out.chunk=91
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(broken),c.byref(out)),-22)
            self.assertEqual(out.chunk,91)

    def test_state_arguments_borrow_memory_and_keep_original_bits(self):
        # Compile the actual host encoder and argument-packing function.
        runtime=Path('serve/offload/prefill.c').read_text()
        start=runtime.index('struct prefill_args {')
        end=runtime.index('\n\n',runtime.index('#define PAF(',start))
        args=runtime[start:end]
        start=runtime.index('static void prefill_rope_args(')
        end=runtime.index('\n}',start)+2
        rotary=runtime[start:end]
        code=r'''
#include <stdint.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef int64_t s64;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#include "models/flash/weights.h"
#include "os/mem/state/checkpoint.h"
struct joint_owner {struct {struct {struct mos_flash_weights weights;} source;s64 delta;} prefill;struct mos_checkpoint_layout state_layout;};
'''+args+'\n'+rotary+r'''
int rotary_arguments(const struct mos_flash_weights *weights,u8 *bytes) {
 struct joint_owner owner={0};owner.prefill.source.weights=*weights;
 struct prefill_args args={0};prefill_rope_args(&owner,&args);
 if(args.error)return args.error;
 memcpy(bytes,args.data,args.used);return args.used;
}
'''

        gdn=next(line for line in runtime.splitlines() if line.startswith(' u64 state='))
        ple=next(line for line in runtime.splitlines()
                 if 'PA64(&a,history)' in line and '->ple_conv' in line)
        code+='''
int gdn_addresses(const struct mos_flash_weights *weights,u64 base,u64 stride,
 u32 gdn,s64 delta,u64 *out) {
 struct joint_owner owner={0},*o=&owner;
 owner.prefill.source.weights=*weights;owner.prefill.delta=delta;
 owner.state_layout.running.gdn=base;owner.state_layout.running.gdn_layer_bytes=stride;
'''+gdn+'''
 state+=(u64)delta;conv+=(u64)delta;
 out[0]=state;out[1]=conv;return 0;
}
int ple_arguments(const struct mos_flash_weights *weights,u64 history,s64 delta,u8 *bytes) {
 struct joint_owner owner={0},*o=&owner;
 owner.prefill.source.weights=*weights;owner.prefill.delta=delta;
 owner.state_layout.running.ple=history;history+=(u64)delta;
 __typeof__(owner.prefill) *p=&owner.prefill;
 struct {u64 ple_query,ple_gated;} buffer={0x800000,0x810000},*b=&buffer;
 struct prefill_args a={0};u64 hidden=0x900000;u32 nb=3;
'''+ple+'''
 if(a.error)return a.error;memcpy(bytes,a.data,a.used);return a.used;
}
'''
        temporary=Path(self.temp.name);shim=temporary/'rotary.c';shim.write_text(code)
        shared=temporary/'rotary.so'
        subprocess.run(['cc','-shared','-fPIC','-Werror','-I','.',str(shim),'-o',str(shared)],check=True)
        host=c.CDLL(str(shared))
        host.rotary_arguments.argtypes=[c.POINTER(Weights),c.c_void_p]
        host.gdn_addresses.argtypes=[c.POINTER(Weights),c.c_uint64,c.c_uint64,c.c_uint32,c.c_int64,c.c_void_p]
        host.ple_arguments.argtypes=[c.POINTER(Weights),c.c_uint64,c.c_int64,c.c_void_p]
        for chunk,extra in ((128,False),(2048,True)):
            data=self.data(chunk,extra);raw=c.create_string_buffer(data);source=Source()
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(source)),0)
            out=c.create_string_buffer(64);c.memset(out,0xa5,64)
            self.assertEqual(host.rotary_arguments(c.byref(source.weights),out),56)
            r=rotary_data(64 if extra else 32)
            expected=struct.pack('<6I3Q2I',*(r[k] for k in
                ('theta_scale','freq_scale','corr_low','corr_high','ext_factor','attn_factor',
                 'mrope','cos','sin','max_pos')),0)
            self.assertEqual(out.raw[:56],expected)
            self.assertEqual(out.raw[56:],b'\xa5'*8)

            view=source.weights.state.contents
            address=(c.c_uint64*2)()
            self.assertEqual(host.gdn_addresses(c.byref(source.weights),0x300000000,0x400000,2,-0x10000000,address),0)
            first=0x300000000-0x10000000+2*0x400000
            self.assertEqual(list(address),[first,first+view.gdn_conv_offset])
            ple=c.create_string_buffer(48);c.memset(ple,0xa5,48)
            self.assertEqual(host.ple_arguments(c.byref(source.weights),0x400000000,-0x10000000,ple),44)
            self.assertEqual(ple.raw[:44],struct.pack('<5QI',0x400000000-0x10000000,0x800000,
                view.ple_conv,0x900000,0x810000,3))
            self.assertEqual(ple.raw[44:],b'\xa5'*4)
