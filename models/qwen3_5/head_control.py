# SPDX-License-Identifier: MIT
"""Original CUDA quantizer/head control over actual native operand evidence.

Only the driver loads/launches the original CUBINs. No GPU instruction, model
runtime, serving setting or quantization implementation is generated here.
"""
import argparse
import ctypes as c
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def plan(observation, image):
    from tests.support.gpu_observation import kernel_parameters
    from models.qwen3_5.blockscaled import specialization, ALPHA
    observation=Path(observation);image=Path(image)
    actual=json.loads((observation/'result.json').read_text())
    registry=json.loads((observation/'registry.json').read_text())
    manifest=json.loads(image.with_name('image.json').read_text())
    descriptors=(observation/'descriptors.bin').read_bytes();push=(observation/'push.bin').read_bytes()
    def calls(entry):
        r=entry['resources']
        return kernel_parameters(push,descriptors,registry['descriptor_va'],r['program'],r['parameter_base'],r['parameter_bytes'])
    def launch(entry,bank):
        raw=descriptors[bank['qmd']-registry['descriptor_va']:bank['qmd']-registry['descriptor_va']+384]
        bits=int.from_bytes(raw,'little');field=lambda hi,lo:bits>>lo&((1<<(hi-lo+1))-1)
        module=next(x for x in manifest['layout']['programs'] if x['entry']==entry['name'])
        return dict(name=entry['name'],module=dict(offset=module['offset'],bytes=module['bytes']),
            grid=[field(1279,1248),field(1295,1280),field(1327,1312)],
            block=[field(1103,1088),field(1119,1104),field(1127,1120)],
            shared=field(1162,1152)*128-entry['resources']['shared_section_bytes'],
            parameters=bank['parameters'].hex())
    quant=next(e for e in registry['entries'] if 'quantize_with_block_size' in e['name'] and e['resources']['parameter_bytes']==52)
    heads=[(e,bank) for e in registry['entries'] if 'MainloopSm120TmaWarpSpecializedBlockScaled' in e['name']
           for bank in calls(e)]
    head,bank=max(heads,key=lambda x:x[1]['qmd'])
    tile,swap,_=specialization(head['name'])
    layout_path=Path('/workspaces/modelos/jobs/qwen35-blockscaled-layout-r3/layout.json')
    layout=next(x for x in json.loads(layout_path.read_text())['layouts'] if x['tile']==tile and x['swap_ab']==swap)
    fields=['descriptor_b','descriptor_a','descriptor_sfb','descriptor_sfa',ALPHA,'descriptor_d'] if swap else [
        'descriptor_a','descriptor_b','descriptor_sfa','descriptor_sfb',ALPHA,'descriptor_d']
    offsets=[layout[x]['offset'] for x in fields]
    tensors={x['name']:dict(offset=x['offset'],bytes=x['bytes']) for x in manifest['layout']['tensors']
             if x['name'] in ('lm_head.weight','lm_head.weight_scale_interleaved','lm_head.alpha')}
    result=dict(format='modelos-original-head-control-v1',observation=str(observation.resolve()),
        image=str(image.resolve()),data_disks=[dict(path=str(image.resolve()),device='vda',readonly=True)],
        quantizer=launch(quant,calls(quant)[-1]),head=launch(head,bank),head_patch_offsets=offsets,
        tensors=tensors,quantization=actual['operand_inputs']['quantization'],vocabulary=actual['vocabulary'],
        original_member_layout=str(layout_path),boundary='Actual sampled native operands, same Image tensors and original CUBINs under stock CUDA; numerical differences are observations, no serving/timing claim')
    for name in ('head-input.bf16','head-packed.u8','head-scales.e4m3','head-input-scale.f32','head.bf16'):
        if not (observation/name).is_file():raise FileNotFoundError(observation/name)
    return result


def freeze(inputs, storage):
    return plan(inputs['observation'],inputs['image'])


def comparison(actual,reference):
    if len(actual)!=len(reference):raise ValueError('Original component output extent differs')
    mismatches=sum(a!=b for a,b in zip(actual,reference))
    first=next((i for i,(a,b) in enumerate(zip(actual,reference)) if a!=b),None)
    return dict(bytes=len(actual),byte_differences=mismatches,first_byte_difference=first)


def head_summary(raw, reference):
    values=[struct.unpack('<f',struct.pack('<I',w[0]<<16))[0] for w in struct.iter_unpack('<H',raw)]
    other=[struct.unpack('<f',struct.pack('<I',w[0]<<16))[0] for w in struct.iter_unpack('<H',reference)]
    order=sorted(range(len(values)),key=lambda i:(math.isnan(values[i]),-values[i] if not math.isnan(values[i]) else 0,i))[:2]
    finite=[abs(a-b) for a,b in zip(values,other) if math.isfinite(a) and math.isfinite(b)]
    return dict(comparison(raw,reference),elements=len(values),
        element_differences=sum(a!=b and not(math.isnan(a) and math.isnan(b)) for a,b in zip(values,other)),
        nan_count=sum(math.isnan(x) for x in values),max_finite_abs_difference=max(finite,default=None),
        top=[dict(token=i,value=values[i] if math.isfinite(values[i]) else None) for i in order])


class Cuda:
    def __init__(self):
        self.driver=c.CDLL('libcuda.so.1');self.allocations=[];self.modules=[]
    def call(self,name,types,*values):
        function=getattr(self.driver,name);function.argtypes=types;function.restype=c.c_int
        status=function(*values)
        if status:
            error=c.c_char_p();self.driver.cuGetErrorName(status,c.byref(error))
            raise RuntimeError('%s: CUDA %d %s'%(name,status,error.value))
    def allocate(self,size):
        at=c.c_uint64();self.call('cuMemAlloc_v2',[c.POINTER(c.c_uint64),c.c_size_t],c.byref(at),size)
        self.allocations.append(at.value);self.call('cuMemsetD8_v2',[c.c_uint64,c.c_ubyte,c.c_size_t],at.value,0,size)
        return at.value
    def upload(self,address,raw):
        data=c.create_string_buffer(raw)
        self.call('cuMemcpyHtoD_v2',[c.c_uint64,c.c_void_p,c.c_size_t],address,c.cast(data,c.c_void_p),len(raw))
    def download(self,address,size):
        data=(c.c_ubyte*size)()
        self.call('cuMemcpyDtoH_v2',[c.c_void_p,c.c_uint64,c.c_size_t],c.cast(data,c.c_void_p),address,size)
        return bytes(data)
    def load(self,image,entry):
        image.seek(entry['module']['offset']);data=c.create_string_buffer(image.read(entry['module']['bytes']))
        module=c.c_void_p();self.call('cuModuleLoadData',[c.POINTER(c.c_void_p),c.c_void_p],c.byref(module),c.cast(data,c.c_void_p))
        self.modules.append(module);function=c.c_void_p()
        self.call('cuModuleGetFunction',[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],c.byref(function),module,entry['name'].encode())
        if entry['shared']:
            self.call('cuFuncSetAttribute',[c.c_void_p,c.c_int,c.c_int],function,8,entry['shared'])
        return function
    def launch(self,function,entry,raw):
        size=c.c_size_t(len(raw));buffer=c.create_string_buffer(raw)
        extra=(c.c_void_p*5)(1,c.cast(buffer,c.c_void_p),2,c.cast(c.byref(size),c.c_void_p),None)
        self.call('cuLaunchKernel',[c.c_void_p,*([c.c_uint]*7),c.c_void_p,c.c_void_p,c.POINTER(c.c_void_p)],
            function,*entry['grid'],*entry['block'],entry['shared'],None,None,extra)
        self.call('cuCtxSynchronize',[])


def worker(config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    observed=Path(config['observation']);cuda=Cuda();ctx=c.c_void_p();result=dict(complete=False,boundary=config['boundary'])
    try:
        cuda.call('cuInit',[c.c_uint],0)
        device=c.c_int();cuda.call('cuDeviceGet',[c.POINTER(c.c_int),c.c_int],c.byref(device),0)
        cuda.call('cuCtxCreate_v2',[c.POINTER(c.c_void_p),c.c_uint,c.c_int],c.byref(ctx),0,device)
        with Path('/dev/vda').open('rb') as image:
            qfn=cuda.load(image,config['quantizer']);hfn=cuda.load(image,config['head'])
            addresses={}
            for name,row in config['tensors'].items():
                address=cuda.allocate(row['bytes']);addresses[name]=address;image.seek(row['offset'])
                for at in range(0,row['bytes'],8<<20):
                    raw=image.read(min(8<<20,row['bytes']-at))
                    if not raw:raise EOFError('Original head tensor is truncated')
                    cuda.upload(address+at,raw)
        for name in ('head-input.bf16','head-packed.u8','head-scales.e4m3','head-input-scale.f32'):
            raw=(observed/name).read_bytes();addresses[name]=cuda.allocate(len(raw));cuda.upload(addresses[name],raw)
        out_bytes=config['vocabulary']*2
        output_va=cuda.allocate(out_bytes)
        reference=(observed/'head.bf16').read_bytes()
        def head(tag):
            raw=bytearray.fromhex(config['head']['parameters'])
            values=[addresses['head-packed.u8'],addresses['lm_head.weight'],addresses['head-scales.e4m3'],
                    addresses['lm_head.weight_scale_interleaved'],addresses['lm_head.alpha'],output_va]
            # Use the original driver's opaque descriptor-address replacement.
            # Compare its bytes with the native producer's explicit base patch.
            backing=c.create_string_buffer(len(raw)+127);pointer=(c.addressof(backing)+127)&~127
            c.memmove(pointer,bytes(raw),len(raw));descriptor_differences=0
            for role,(offset,value) in enumerate(zip(config['head_patch_offsets'],values)):
                if role==4:
                    c.memmove(pointer+offset,struct.pack('<Q',value),8)
                else:
                    cuda.call('cuTensorMapReplaceAddress',[c.c_void_p,c.c_void_p],pointer+offset,value)
                    after=c.string_at(pointer+offset,128)
                    expected=struct.pack('<Q',value)+raw[offset+8:offset+128]
                    descriptor_differences+=sum(a!=b for a,b in zip(after,expected))
            cuda.launch(hfn,config['head'],c.string_at(pointer,len(raw)))
            data=cuda.download(output_va,out_bytes);(output/(tag+'.bf16')).write_bytes(data)
            result[tag]=dict(head_summary(data,reference),tensor_map_address_byte_differences=descriptor_differences)
        head('native_quantized_input')
        raw=bytearray.fromhex(config['quantizer']['parameters'])
        for offset,name in ((16,'head-input.bf16'),(24,'head-input-scale.f32'),(32,'head-packed.u8'),(40,'head-scales.e4m3')):
            struct.pack_into('<Q',raw,offset,addresses[name])
        cuda.launch(qfn,config['quantizer'],bytes(raw))
        for name in ('head-packed.u8','head-scales.e4m3'):
            reference_data=(observed/name).read_bytes();data=cuda.download(addresses[name],len(reference_data))
            (output/('cuda-'+name)).write_bytes(data);result[name]=comparison(data,reference_data)
        head('cuda_quantized_input')
        result['complete']=True
    except BaseException as error:
        result['error']=repr(error)
        raise
    finally:
        if ctx.value:
            for module in reversed(cuda.modules):cuda.driver.cuModuleUnload(module)
            for at in reversed(cuda.allocations):cuda.driver.cuMemFree_v2(c.c_uint64(at))
            cuda.driver.cuCtxDestroy_v2(ctx)
        (output/'done.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['plan','worker'])
    parser.add_argument('inputs',type=Path);parser.add_argument('output',type=Path,nargs='?')
    a=parser.parse_args();config=json.loads(a.inputs.read_text())
    if a.mode=='plan':print(json.dumps(plan(config['observation'],config['image']),indent=2))
    else:worker(config,a.output)


if __name__=='__main__':main()
