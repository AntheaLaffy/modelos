"""Original three-helper CUDA component versus a source fused kernel.

Only the shared stock CUDA guest calls this diagnostic. The production native
forward and its exact serving gates are unchanged.
"""
import ctypes as c
import importlib
import json
from pathlib import Path
import statistics


class Helper(c.Structure):
    _fields_ = [("kind",c.c_uint32),("rows",c.c_uint32),
                ("bindings",c.c_uint64*5),("kv_slots",c.c_uint64),
                ("epsilon_bits",c.c_uint32),("reserved",c.c_uint32)] + [(n,c.c_uint32) for n in ("hidden_size","intermediate_size","query_heads","kv_heads","head_dim")]


def compile_kernel(output, fmad, fast_math=False, stage="full", rope_fma="compiler", configuration=None):
    import torch
    base = Path(torch.__file__).resolve().parent.parent / "nvidia/cu13"
    rtc = c.CDLL(str(base / "lib/libnvrtc.so.13"))
    source = (Path(__file__).resolve().parents[2] / "serve/gpu-native/qkv_fusion.cu").read_bytes()
    if stage == "norm":
        # Diagnostic cut immediately after the retained BF16 norm boundary.
        source = source.replace(b"    int64_t position=positions[token],slot=slots[token];", b"""
#pragma unroll
    for(unsigned i=0;i<8;i++) x.values[i]=__float2bfloat16_rn(normalized[i]);
    *reinterpret_cast<uint4 *>(input)=x.words;
    return;
    int64_t position=positions[token],slot=slots[token];""")
    if rope_fma != "compiler":
        original = b"float rotated=lane<8?normalized[i]*cosine-other*sine:\n                            other*sine+normalized[i]*cosine;"
        expressions = {
            "first": b"float rotated=lane<8?__fmaf_rn(normalized[i],cosine,-__fmul_rn(other,sine)):\n                            __fmaf_rn(other,sine,__fmul_rn(normalized[i],cosine));",
            "second": b"float rotated=lane<8?__fmaf_rn(-other,sine,__fmul_rn(normalized[i],cosine)):\n                            __fmaf_rn(normalized[i],cosine,__fmul_rn(other,sine));",
        }
        source = source.replace(original,expressions[rope_fma])
    if configuration is None:
        raise ValueError("Kernel compilation requires the model configuration")
    defines=dict(MODEL_HIDDEN=configuration["hidden_size"],MODEL_QUERY_HEADS=configuration["num_attention_heads"],MODEL_KV_HEADS=configuration["num_key_value_heads"],MODEL_HEAD_DIM=configuration["head_dim"],MODEL_POSITIONS=configuration["max_position_embeddings"])
    program = c.c_void_p()
    rtc.nvrtcCreateProgram.argtypes = [c.POINTER(c.c_void_p),c.c_char_p,c.c_char_p,c.c_int,c.c_void_p,c.c_void_p]
    rc = rtc.nvrtcCreateProgram(c.byref(program),source,b"qkv_fusion.cu",0,None,None)
    if rc: raise RuntimeError(f"nvrtcCreateProgram {rc}")
    try:
        options = [b"--std=c++17",b"--gpu-architecture=sm_120",
                   ("--fmad="+str(fmad).lower()).encode(),
                   ("--include-path="+str(base / "include")).encode()]
        options += [("-D"+key+"="+str(value)).encode() for key,value in defines.items()]
        if fast_math: options.append(b"--use_fast_math")
        argv = (c.c_char_p*len(options))(*options)
        rtc.nvrtcCompileProgram.argtypes = [c.c_void_p,c.c_int,c.POINTER(c.c_char_p)]
        rc = rtc.nvrtcCompileProgram(program,len(options),argv)
        size = c.c_size_t()
        rtc.nvrtcGetProgramLogSize(program,c.byref(size))
        log = c.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(program,log)
        tag = ("fmad" if fmad else "no-fmad") + ("-fast-math" if fast_math else "") + ("-norm" if stage == "norm" else "") + ("-rope-"+rope_fma if rope_fma != "compiler" else "")
        (output / (tag+"-compile.log")).write_bytes(log.value)
        if rc: raise RuntimeError(f"NVRTC {rc}: {log.value.decode()}")
        rtc.nvrtcGetCUBINSize(program,c.byref(size))
        binary = c.create_string_buffer(size.value)
        rc = rtc.nvrtcGetCUBIN(program,binary)
        if rc: raise RuntimeError(f"nvrtcGetCUBIN {rc}")
        path = output / (tag+".cubin")
        path.write_bytes(binary.raw)
        return path
    finally:
        rtc.nvrtcDestroyProgram(c.byref(program))


def run(directory, library, api, functions, output):
    import torch
    linear = importlib.import_module("serve.gpu-native.linear_check")
    layout = importlib.import_module("serve.gpu-native.matmul_inventory").driver_layout
    root = Path(output) / "qkv-fusion-programs"
    root.mkdir()
    driver = c.CDLL("libcuda.so.1")
    modules, keep = [], []
    compiled = []
    for fmad,fast_math,stage,rope_fma in ((True,False,"full","compiler"),):
        model=json.loads((Path(directory)/"model.json").read_text())
        path = compile_kernel(root,fmad,fast_math,stage,rope_fma,model["configuration"])
        binary = c.create_string_buffer(path.read_bytes())
        module, function = c.c_void_p(), c.c_void_p()
        api("cuModuleLoadData",[c.POINTER(c.c_void_p),c.c_void_p],c.byref(module),binary)
        api("cuModuleGetFunction",[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],c.byref(function),module,b"qkv_norm_rope_store")
        ranges, registers, shared, handle_api = layout(driver,function)
        expected = [0,8,8,8,16,8,24,8,32,8,40,8,48,8,56,8,64,4,72,8,80,4]
        if ranges != expected: raise ValueError(f"Unexpected fused source ABI {ranges}")
        compiled.append((function,dict(file=str(path),entry="qkv_norm_rope_store",
            bytes=path.stat().st_size,parameters=ranges,registers=registers,
            static_shared=shared,dynamic_shared=0,block=[128,1,1],fmad=fmad,fast_math=fast_math,stage=stage,rope_fma=rope_fma,production_rope="explicit-cosine-FMA",handle_api=handle_api)))
        modules.append(module);keep.append(binary)
    build = library.modelos_fixture_helper
    build.argtypes = [c.POINTER(Helper),c.c_void_p,linear.CALLBACK]
    build.restype = c.c_int
    def original_ops(m,qkv,qw,kw,rope,positions,slots,k,v,limit):
        result = []
        @linear.CALLBACK
        def emit(_context,pointer):
            result.append(linear.Op.from_buffer_copy(pointer.contents));return 0
        for kind,bindings in ((2,[qkv,qw,kw,0,0]),(3,[qkv,rope,positions,0,0]),(4,[qkv,k,v,slots,0])):
            h = Helper(kind,m,(c.c_uint64*5)(*bindings),limit,0x358637bd,0,1024,3072,16,8,128)
            if build(c.byref(h),None,emit):raise ValueError("Original helper factory rejected live component bindings")
        if [x.role for x in result] != [3,4,5]:raise ValueError("Incomplete original three-helper sequence")
        return result
    def measure(body,count):
        stream,graph = torch.cuda.Stream(),torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph,stream=stream):body(stream)
        graph.replay();graph.replay();torch.cuda.synchronize()
        times=[]
        for _ in range(5):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();graph.replay();end.record();end.synchronize()
            times.append(start.elapsed_time(end)/count)
        return dict(device_ms_median=statistics.median(times),device_ms_min=min(times),
                    device_ms_max=max(times),device_ms_samples=times)
    torch.manual_seed(73)
    results=[]
    for m in (1,4,16,32,64):
        count,limit=28,3*m+5
        inputs=torch.randn((count,m,4096),device="cuda",dtype=torch.bfloat16)
        inputs[0].zero_();inputs[1].mul_(0.0001);inputs[2].mul_(1000)
        qw=torch.randn((count,128),device="cuda",dtype=torch.bfloat16)
        kw=torch.randn_like(qw)
        rope=torch.randn((40960,128),device="cuda",dtype=torch.float32)
        positions=torch.tensor(([0,127,128,511,1024,40959]*((m+5)//6))[:m],device="cuda",dtype=torch.int64)
        slots=torch.arange(m,device="cuda",dtype=torch.int64)*3+1
        slots[0]=0
        reference=inputs.clone();actual=inputs.clone()
        rk=torch.full((count,limit,1024),0.125,device="cuda",dtype=torch.bfloat16)
        rv=torch.full_like(rk,-0.25);ak=rk.clone();av=rv.clone()
        ops=[original_ops(m,reference[i].data_ptr(),qw[i].data_ptr(),kw[i].data_ptr(),
              rope.data_ptr(),positions.data_ptr(),slots.data_ptr(),rk[i].data_ptr(),rv[i].data_ptr(),limit)
             for i in range(count)]
        for seq in ops:linear.launch_cuda(api,functions,seq[0])
        expected_norm=reference.clone()
        for seq in ops:
            for op in seq[1:]:linear.launch_cuda(api,functions,op)
        expected_qkv=reference.clone();expected_k=rk.clone();expected_v=rv.clone()
        canonical={}
        for stage in dict.fromkeys(meta["stage"] for _,meta in compiled):
            def ordinary(stream):
                for i,seq in enumerate(ops):
                    reference[i].copy_(inputs[i])
                    for op in (seq if stage == "full" else seq[:1]):
                        linear.launch_cuda(api,functions,op,stream=stream.cuda_stream,synchronize=False,configure=False)
            canonical[stage]=measure(ordinary,count)
        for function,meta in compiled:
            def launch(i,stream=None,synchronize=True):
                args=[c.c_uint64(p) for p in (actual[i].data_ptr(),qw[i].data_ptr(),kw[i].data_ptr(),
                    rope.data_ptr(),positions.data_ptr(),slots.data_ptr(),ak[i].data_ptr(),av[i].data_ptr())]
                args += [c.c_uint32(m),c.c_uint64(limit),c.c_float(1e-6)]
                argv=(c.c_void_p*len(args))(*[c.cast(c.byref(x),c.c_void_p) for x in args])
                api("cuLaunchKernel",[c.c_void_p,*([c.c_uint]*7),c.c_void_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)],
                    function,3*m,1,1,128,1,1,0,stream,argv,None)
                if synchronize:api("cuCtxSynchronize",[])
            actual.copy_(inputs);ak.fill_(0.125);av.fill_(-0.25)
            for i in range(count):launch(i)
            norm_only=meta["stage"] == "norm"
            comparison=(("qkv",actual,expected_norm),) if norm_only else (
                ("qkv",actual,expected_qkv),("k_cache",ak,expected_k),("v_cache",av,expected_v))
            mismatch={name:int((a.view(torch.int16)!=b.view(torch.int16)).sum().item())
                      for name,a,b in comparison}
            examples={}
            for name,a,b in comparison:
                indices=(a.view(torch.int16)!=b.view(torch.int16)).nonzero()[:8].tolist()
                examples[name]=[dict(index=index,actual=float(a[tuple(index)].item()),
                    expected=float(b[tuple(index)].item())) for index in indices]
                if name == "qkv" and not norm_only:
                    for example in examples[name]:
                        layer,token,dimension=example["index"]
                        low=dimension//128*128+dimension%64
                        position=int(positions[token].item())
                        example["rope_operands"]=dict(
                            norm_low=float(expected_norm[layer,token,low].item()),
                            norm_high=float(expected_norm[layer,token,low+64].item()),
                            cosine=float(rope[position,dimension%64].item()),
                            sine=float(rope[position,64+dimension%64].item()),
                            output_half="low" if dimension%128<64 else "high")
            finite=all(bool(torch.isfinite(x).all().item()) for x in (actual,ak,av))
            item=dict(rows=m,layers=count,positions=[0,127,128,511,1024,40959][:m],
                includes_reserved_slot_zero=True,cache_slots=limit,mismatches=mismatch,difference_examples=examples,
                finite=finite,exact_bf16=not any(mismatch.values()),program=meta,canonical_device=canonical[meta["stage"]])
            if finite:
                def fused(stream):
                    for i in range(count):
                        actual[i].copy_(inputs[i]);launch(i,stream.cuda_stream,False)
                item.update(measure(fused,count))
            results.append(item)
            print("SOURCE_QKV_FUSION",json.dumps(item),flush=True)
            (Path(output)/"qkv-fusion-progress.json").write_text(json.dumps(results,indent=2)+"\n")
        del inputs,qw,kw,rope,positions,slots,reference,actual,rk,rv,ak,av,expected_qkv,expected_k,expected_v,expected_norm,ops
    result=dict(pass_=all(x["finite"] for x in results),cases=results,
        boundary="Original Rust helper factories/retained CUDA programs versus source NVRTC fused QK norm/rope/KV store,28 inputs/layers, explicit sine-product rounding then cosine FMA, complete fusion, five CUDA graph samples including identical input reset; complete QKV and K/V bank BF16 comparisons including reserved/untouched slots; no native serving or model-token qualification")
    (Path(output)/"qkv-fusion-candidates.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
