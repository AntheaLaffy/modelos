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
_ATTENTION_CORES = {}
_ATTENTION_CALLS = collections.Counter()


@torch.library.custom_op("modelos_trace::qwen_offset_rmsnorm", mutates_args=(), device_types="cpu")
def qwen_offset_rmsnorm(hidden: torch.Tensor, stored_weight: torch.Tensor, definition: str) -> torch.Tensor:
    if _LIBRARY is None:
        raise RuntimeError("configure the Trace reference dataset before CPU execution")
    return _LIBRARY.qwen_offset_rmsnorm(hidden, stored_weight, definition)


@qwen_offset_rmsnorm.register_fake
def _fake_rmsnorm(hidden, stored_weight, definition):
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


def original_causal_mask(config,query):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.masking_utils import create_causal_mask
    cfg=Qwen3_5TextConfig(**config)
    cfg._attn_implementation="eager"
    hidden=query.new_empty((query.shape[0],query.shape[2],cfg.hidden_size))
    return create_causal_mask(config=cfg,inputs_embeds=hidden,attention_mask=None,past_key_values=None)


@torch.library.custom_op("modelos_trace::causal_gqa",mutates_args=(),device_types="cpu")
def causal_gqa(region: str, inputs: list[torch.Tensor]) -> torch.Tensor:
    entry=_ATTENTION_CORES[region]
    q,k,v,mask=[inputs[entry["indices"][name]] for name in ["query","key","value","mask"]]
    expected=original_causal_mask(entry["config"],q)
    if not torch.equal(mask,expected):
        # Keep the actual source mask semantics when the causal Definition
        # cannot describe this input (for example, padding or an unmasked call).
        _ATTENTION_CALLS["original_masked_core"]+=1
        return entry["original"](*inputs)
    _ATTENTION_CALLS["trace_causal_composition"]+=1
    indptr=torch.tensor([0,q.shape[2]],dtype=torch.int32,device=q.device)
    output,_=entry["library"].grouped_causal_attention(
        q[0].transpose(0,1).contiguous(),k[0].transpose(0,1).contiguous(),
        v[0].transpose(0,1).contiguous(),indptr,indptr,entry["scale"])
    return output.unsqueeze(0)


@causal_gqa.register_fake
def _fake_causal_gqa(region,inputs):
    entry=_ATTENTION_CORES[region]
    return inputs[0].new_empty(entry["shape"])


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
    def __init__(self, pattern_export, definitions, model_config=None):
        global _LIBRARY
        self.library = TraceAdapters(definitions)
        self.gdn_regions = []
        self.gemm_regions = []
        self.attention_regions = []
        self.attention_unhandled = []
        self.model_config = model_config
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
        constants = {n.args[1] for n in self.pattern.graph.nodes
            if n.op=="call_function" and n.target==torch.ops.aten.add.Tensor
            and len(n.args)>1 and isinstance(n.args[1],float)}
        if constants != {1.0, 1e-6}:
            raise ValueError("the selected offset/epsilon differs from this reference adapter")
        graph = torch.fx.Graph()
        weight = graph.placeholder(self.weight.name)
        hidden = graph.placeholder(self.hidden.name)
        result = graph.call_function(torch.ops.modelos_trace.qwen_offset_rmsnorm.default,(hidden,weight,"matched_from_definition"))
        graph.output((result,))
        self.replacement = torch.fx.GraphModule({},graph)

    def compatible(self, match, original_graph, pattern_graph):
        w = match.nodes_map[self.weight].meta.get("val")
        x = match.nodes_map[self.hidden].meta.get("val")
        if not isinstance(w,torch.Tensor) or not isinstance(x,torch.Tensor) or w.ndim!=1 or x.shape[-1]!=w.shape[0]:
            return False
        definition=self.library.rms_definitions.get(w.shape[0])
        if definition is None:
            return False
        schema=self.library.definitions[definition][1]
        return (w.dtype==getattr(torch,schema["inputs"]["weight"]["dtype"])
            and x.dtype==getattr(torch,schema["inputs"]["hidden_states"]["dtype"]))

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
                    weight = replacement.nodes_map[self.weight].meta["val"]
                    definition = self.library.rms_definitions[weight.shape[0]]
                    node.args = (*node.args[:2],definition)
                    node.meta["trace_definition"] = definition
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

    def apply_attention(self,exported):
        # Flash's QSA is a different source contract and is not selected.
        if not self.model_config or self.model_config.get("model_type")!="qwen3_5_text":
            return 0
        graph=exported.graph_module.graph
        nodes=list(graph.nodes);position={n:i for i,n in enumerate(nodes)}
        selected={n for n in nodes if n.op=="call_function"
            and "= attention_interface(" in str(n.meta.get("stack_trace",""))}
        if not selected:
            return 0
        outputs=[n for n in nodes if n in selected and any(u not in selected for u in n.users)]
        if len(outputs)!=1:
            self.attention_unhandled.append(dict(reason="multiple attention outputs"));return 0
        first=min(position[n] for n in selected)
        split=split_module(exported.graph_module,exported.graph_module,
            lambda n:1 if n in selected else (0 if position[n]<first else 2),
            keep_original_order=True,keep_original_node_name=True)
        core=split.get_submodule("submod_1")
        placeholders=[n for n in core.graph.nodes if n.op=="placeholder"]
        matmuls=[n for n in core.graph.nodes if n.op=="call_function" and n.target==torch.ops.aten.matmul.default]
        if len(placeholders)!=4 or len(matmuls)!=2:
            self.attention_unhandled.append(dict(reason="different attention core ports"));return 0
        def roots(node):
            return {node} if node.op=="placeholder" else set().union(*(roots(x) for x in node.all_input_nodes))
        def single(node):
            found=roots(node)
            return next(iter(found)) if len(found)==1 else None
        score,out=matmuls
        q,k,v=single(score.args[0]),single(score.args[1]),single(out.args[1])
        remaining=set(placeholders)-{q,k,v}
        scales=[n.args[1] for n in score.users if n.op=="call_function" and n.target==torch.ops.aten.mul.Tensor
            and n.args[0] is score and isinstance(n.args[1],(int,float))]
        if None in {q,k,v} or len({q,k,v})!=3 or len(remaining)!=1 or len(scales)!=1:
            self.attention_unhandled.append(dict(reason="different attention operand ancestry"));return 0
        mask=remaining.pop()
        by_name={n.name:n for n in nodes};inputs=[by_name[n.name] for n in placeholders]
        qv,kv,vv=[n.meta.get("val") for n in [q,k,v]]
        original=outputs[0];value=original.meta["val"]
        if (not all(isinstance(t,torch.Tensor) and t.dtype==torch.bfloat16 and t.ndim==4 for t in [qv,kv,vv])
            or tuple(qv.shape)!=(1,24,qv.shape[2],256) or tuple(kv.shape)!=(1,4,qv.shape[2],256)
            or tuple(vv.shape)!=tuple(kv.shape) or tuple(value.shape)!=(1,qv.shape[2],24,256)):
            self.attention_unhandled.append(dict(reason="different source attention geometry"));return 0
        region="attention_core_"+str(len(_ATTENTION_CORES))
        indices={name:placeholders.index(node) for name,node in [("query",q),("key",k),("value",v),("mask",mask)]}
        entry=dict(original=cpu_reference(core),shape=tuple(value.shape),indices=indices,
            config=self.model_config,scale=scales[0],library=self.library)
        _ATTENTION_CORES[region]=entry
        with graph.inserting_before(original):
            replacement=graph.call_function(torch.ops.modelos_trace.causal_gqa.default,(region,inputs))
        replacement.meta=dict(original.meta)
        replacement.meta["trace_definition"]=TraceAdapters.GQA
        replacement.meta["trace_adapter"]="q27_source_masked_causal_gqa_head_composition"
        replacement.meta["trace_contract"]=dict(cpu_reference="four original h8/kv1/d256 Trace calls for standard causal mask",
            ports={name:inputs[index].name for name,index in indices.items()},scale=scales[0],source_operations=len(selected),
            mask="live input; compare original Transformers create_causal_mask, otherwise execute original exported masked core",
            precision="Trace FP32 logits/probabilities versus original eager BF16 intermediates; differences reported",
            native_binding="not installed; no paged-cache, quantized or GPU equivalence")
        original.replace_all_uses_with(replacement)
        for node in reversed(nodes):
            if node in selected:graph.erase_node(node)
        graph.lint();exported.graph_module.recompile()
        self.attention_regions.append(dict(original=core,inputs=inputs,replacement=replacement,entry=entry))
        return 1

    def apply(self,exported):
        return dict(rmsnorm=self.apply_rms(exported),gdn=self.apply_gdn(exported),gemm=self.apply_gemm(exported),attention=self.apply_attention(exported))

    def reference_counts(self):
        return dict(trace=dict(self.library.calls),exported_gdn_core=_GDN_CPU_CALLS,attention=dict(_ATTENTION_CALLS))

    @staticmethod
    def calls(stages):
        counts=collections.Counter()
        for stage in stages:
            descriptor=json.loads(stage["op"])
            contract=descriptor.get("trace_vocabulary")
            if contract:
                counts[contract["definition"]]+=1
        return dict(counts)
