# SPDX-License-Identifier: MIT
"""Library FX pattern replacement backed by an imported Trace CPU adapter."""
import copy
import collections
import json
import torch
from torch.fx import subgraph_rewriter
from torch.fx.passes.split_module import split_module
from torch.utils import _pytree
from adapters import TraceAdapters

_LIBRARY = None
_GDN_CORES = {}
_GDN_CPU_CALLS = 0


@torch.library.custom_op("modelos_trace::qwen_offset_rmsnorm", mutates_args=(), device_types="cpu")
def qwen_offset_rmsnorm(hidden: torch.Tensor, stored_weight: torch.Tensor) -> torch.Tensor:
    if _LIBRARY is None:
        raise RuntimeError("configure the Trace reference dataset before CPU execution")
    return _LIBRARY.qwen_offset_rmsnorm(hidden, stored_weight)


@qwen_offset_rmsnorm.register_fake
def _fake_rmsnorm(hidden, stored_weight):
    return torch.empty_like(hidden)


@torch.library.custom_op("modelos_trace::gdn_exported_core",mutates_args=(),device_types="cpu")
def gdn_exported_core(region: str, inputs: list[torch.Tensor]) -> torch.Tensor:
    global _GDN_CPU_CALLS
    if region not in _GDN_CORES:
        raise RuntimeError("configure the original exported GDN region before execution")
    _GDN_CPU_CALLS += 1
    return _GDN_CORES[region][0](*inputs)


@gdn_exported_core.register_fake
def _fake_gdn(region,inputs):
    if region not in _GDN_CORES:
        raise RuntimeError("configure GDN output metadata before fake execution")
    _,shape,dtype = _GDN_CORES[region]
    return torch.empty(shape,dtype=dtype,device=inputs[0].device)


@torch.library.custom_op("modelos_trace::reference_gemm",mutates_args=(),device_types="cpu")
def reference_gemm(definition: str, left: torch.Tensor, right: torch.Tensor, transpose_right: bool) -> torch.Tensor:
    if _LIBRARY is None:
        raise RuntimeError("configure the Trace dataset before CPU execution")
    # Source mm uses [M,K]@[K,N]; the original Trace ABI takes [M,K],[N,K].
    # Preserve source BF16 instead of converting to the base FP16 schema.
    result=_LIBRARY.reference(definition,left.reshape(-1,left.shape[-1]),right.T if transpose_right else right)
    return result.reshape(*left.shape[:-1],result.shape[-1])


@reference_gemm.register_fake
def _fake_gemm(definition,left,right,transpose_right):
    return left.new_empty((*left.shape[:-1],right.shape[1] if transpose_right else right.shape[0]))


def cpu_reference(gm):
    """Execute the original library export on CPU; preserve all value ops."""
    result=copy.deepcopy(gm)
    def device(value):
        return torch.device("cpu") if isinstance(value,torch.device) and value.type=="meta" else value
    for node in result.graph.nodes:
        node.args=_pytree.tree_map(device,node.args)
        node.kwargs=_pytree.tree_map(device,node.kwargs)
    result.recompile()
    return result


class TraceCanonicalizer:
    def __init__(self, pattern_export, definitions):
        global _LIBRARY
        self.library = TraceAdapters(definitions)
        self.gdn_regions = []
        self.gemm_regions = []
        self.gdn_unhandled = []
        _LIBRARY = self.library
        if pattern_export is None:
            self.pattern = None
            return
        self.pattern = copy.deepcopy(pattern_export.run_decompositions({}).graph_module)
        # Value-graph matching ignores void metadata assertions. Keep those
        # original guards in the target graph; deleting them from the pattern
        # avoids a PyTorch rewriter map lookup for non-value anchor nodes.
        for node in list(self.pattern.graph.nodes):
            if node.op=="call_function" and node.target==torch.ops.aten._assert_tensor_metadata.default and not node.users:
                self.pattern.graph.erase_node(node)
        self.pattern.recompile()
        placeholders = [n for n in self.pattern.graph.nodes if n.op == "placeholder"]
        if len(placeholders) != 2:
            raise ValueError("the original RMSNorm export must bind weight and hidden")
        self.weight, self.hidden = placeholders
        self.output = next(n for n in self.pattern.graph.nodes if n.op == "output").all_input_nodes[0]
        schema = self.library.definitions[TraceAdapters.RMS][1]
        self.width = schema["axes"]["hidden_size"]["value"]
        self.hidden_dtype = getattr(torch, schema["inputs"]["hidden_states"]["dtype"])
        self.weight_dtype = getattr(torch, schema["inputs"]["weight"]["dtype"])
        constants = {n.args[1] for n in self.pattern.graph.nodes
            if n.op=="call_function" and n.target==torch.ops.aten.add.Tensor
            and len(n.args)>1 and isinstance(n.args[1],float)}
        if constants != {1.0, 1e-6}:
            raise ValueError("the selected offset/epsilon differs from this reference adapter")
        graph = torch.fx.Graph()
        weight = graph.placeholder(self.weight.name)
        hidden = graph.placeholder(self.hidden.name)
        result = graph.call_function(torch.ops.modelos_trace.qwen_offset_rmsnorm.default,(hidden,weight))
        graph.output((result,))
        self.replacement = torch.fx.GraphModule({},graph)

    def compatible(self, match, original_graph, pattern_graph):
        w = match.nodes_map[self.weight].meta.get("val")
        x = match.nodes_map[self.hidden].meta.get("val")
        return (isinstance(w,torch.Tensor) and isinstance(x,torch.Tensor)
            and tuple(w.shape)==(self.width,) and x.shape[-1]==self.width
            and w.dtype==self.weight_dtype and x.dtype==self.hidden_dtype)

    def apply_rms(self, exported):
        if self.pattern is None:
            return 0
        replacements = subgraph_rewriter.replace_pattern_with_filters(
            exported.graph_module,self.pattern,self.replacement,match_filters=[self.compatible])
        for replacement in replacements:
            original = replacement.nodes_map[self.output]
            for node in replacement.replacements:
                if node.op=="call_function" and node.target==torch.ops.modelos_trace.qwen_offset_rmsnorm.default:
                    node.meta = dict(original.meta)
                    node.meta["trace_definition"] = TraceAdapters.RMS
                    node.meta["trace_adapter"] = "qwen_fp32_offset_weight_rmsnorm"
                    node.meta["trace_contract"] = dict(cpu_reference="original Trace reference",
                        reference_abi="FP32 hidden/effective weight/output, source BF16 cast")
        exported.graph_module.graph.lint()
        exported.graph_module.recompile()
        return len(replacements)


    def apply_gdn(self,exported):
        graph=exported.graph_module.graph
        nodes=list(graph.nodes);position={n:i for i,n in enumerate(nodes)}
        selected={n for n in nodes if n.op=="call_function"
                  and "torch_chunk_gated_delta_rule" in str(n.meta.get("stack_trace",""))}
        if not selected:
            return 0
        outputs=[n for n in nodes if n in selected and any(u not in selected for u in n.users)]
        if len(outputs)!=1:
            self.gdn_unhandled.append(dict(reason="multiple region outputs",nodes=[n.name for n in outputs]))
            return 0
        first=min(position[n] for n in selected)
        def partition(node):
            return 1 if node in selected else (0 if position[node]<first else 2)
        split=split_module(exported.graph_module,exported.graph_module,partition,
            keep_original_order=True,keep_original_node_name=True)
        core=split.get_submodule("submod_1")
        placeholders=[n for n in core.graph.nodes if n.op=="placeholder"]
        by_name={n.name:n for n in nodes}
        inputs=[by_name[n.name] for n in placeholders]
        if len(inputs)!=5 or any(not isinstance(n.meta.get("val"),torch.Tensor) for n in inputs):
            self.gdn_unhandled.append(dict(reason="different core inputs",nodes=[n.name for n in inputs]))
            return 0
        original=outputs[0]
        value=original.meta["val"]
        region="gdn_core_"+str(len(_GDN_CORES))
        _GDN_CORES[region]=(cpu_reference(core),tuple(value.shape),value.dtype)
        ports=[dict(name=n.name,shape=[str(x) for x in n.meta["val"].shape],
                    dtype=str(n.meta["val"].dtype),producer=str(n.target)) for n in inputs]
        with graph.inserting_before(original):
            replacement=graph.call_function(torch.ops.modelos_trace.gdn_exported_core.default,(region,inputs))
        replacement.meta=dict(original.meta)
        replacement.meta["trace_definition"]=TraceAdapters.GDN
        replacement.meta["trace_adapter"]="exported_log_gate_linear_beta_gdn"
        replacement.meta["trace_contract"]=dict(
            description="nearest raw-gate Trace GDN Definition plus an explicit port/shape adapter",
            cpu_reference="original torch.export library region, not the raw-gate Trace reference",
            ports=ports,source_operations=len(selected),
            gates="source log decay and precomputed linear beta; dtypes retained",
            state="implicit zero; no state input/output in this no-cache export",
            normalization="original exported FP32 normalization/scale ops retained inside CPU reference",
            native_api_candidate="flashinfer.gdn_prefill.chunk_gated_delta_rule",
            native_binding="not installed; normalization/state-layout precision remains to be checked")
        original.replace_all_uses_with(replacement)
        for node in reversed(nodes):
            if node in selected:
                graph.erase_node(node)
        graph.lint();exported.graph_module.recompile()
        self.gdn_regions.append(dict(inputs=inputs,original=core,ports=ports,
                                     source_operations=len(selected),replacement=replacement))
        return 1

    def apply_gemm(self,exported):
        graph=exported.graph_module.graph
        count=0
        for node in list(graph.nodes):
            if node.op!="call_function" or node.target not in {torch.ops.aten.mm.default,torch.ops.aten.linear.default}:
                continue
            if len(node.args)>2 and node.args[2] is not None or node.kwargs.get("bias") is not None:
                continue
            transpose_right=node.target==torch.ops.aten.mm.default
            left,right=node.args[:2]
            x=left.meta.get("val");w=right.meta.get("val");out=node.meta.get("val")
            if not all(isinstance(v,torch.Tensor) for v in [x,w,out]) or w.ndim!=2 or x.ndim<2:
                continue
            if x.dtype not in {torch.float16,torch.bfloat16} or w.dtype!=x.dtype or out.dtype!=x.dtype:
                continue
            # Match original constant dimensions exactly; do not infer support
            # by padding, concatenating or replacing a quantized operation.
            k,n=(w.shape[0],w.shape[1]) if transpose_right else (w.shape[1],w.shape[0])
            if not all(isinstance(s,int) for s in [x.shape[-1],k,n]):
                continue
            if x.shape[-1]!=k:
                continue
            definition=self.library.gemm_definitions.get((n,k))
            if definition is None:
                continue
            with graph.inserting_before(node):
                replacement=graph.call_function(torch.ops.modelos_trace.reference_gemm.default,(definition,left,right,transpose_right))
            replacement.meta=dict(node.meta)
            replacement.meta["trace_definition"]=definition
            replacement.meta["trace_adapter"]="source_dtype_transpose_rhs_reference_gemm"
            replacement.meta["trace_contract"]=dict(cpu_reference="original Trace reference",
                source_dtype=str(x.dtype),base_definition_dtype="float16",
                reference_abi="source dtype preserved; flatten leading activation axes; RHS uses original [N,K] port",
                source_operation=str(node.target),transpose_rhs=transpose_right,
                constant_axes=dict(N=n,K=k),
                native_binding="not installed; logical BF16 reference is not NVFP4/IQ3_S execution")
            node.replace_all_uses_with(replacement)
            self.gemm_regions.append(dict(original=node,replacement=replacement,definition=definition))
            graph.erase_node(node);count+=1
        graph.lint();exported.graph_module.recompile()
        return count

    def apply(self,exported):
        return dict(rmsnorm=self.apply_rms(exported),gdn=self.apply_gdn(exported),gemm=self.apply_gemm(exported))

    def reference_counts(self):
        return dict(trace=dict(self.library.calls),exported_gdn_core=_GDN_CPU_CALLS)

    @staticmethod
    def calls(stages):
        counts=collections.Counter()
        for stage in stages:
            descriptor=json.loads(stage["op"])
            contract=descriptor.get("trace_vocabulary")
            if contract:
                counts[contract["definition"]]+=1
        return dict(counts)
