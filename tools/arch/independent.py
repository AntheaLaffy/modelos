# SPDX-License-Identifier: MIT
"""Independent torch.export dataflow -> MOSARC01. No native graph is read."""
import collections
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Port:
    kind: int
    index: int


class Compiler:
    def __init__(self):
        self.capacity = [0, 0]  # persistent hidden and final logits
        self.reserved = 2
        self.family = "q27"
        self.roles = {"weights": [], "live": []}
        self.role_index = {}
        self.stages = []
        self.fragments = {}
        self.phase = 0
        self.normalized = {}
        self.canonicalizer = None
        self.canonical_matches = {}

    def external(self, kind, key, data):
        group = "weights" if kind == 1 else "live"
        identity = (kind, key)
        if identity not in self.role_index:
            index = len(self.roles[group])
            self.role_index[identity] = index
            self.roles[group].append(dict(index=index, key=key, **data))
        return Port(kind, self.role_index[identity])

    def fragment(self, ep, fragment, layer, output_slot, selected=None, fixed_outputs=None, input_aliases=None):
        import torch
        from torch.utils import _pytree as pytree
        from torch.utils._sympy.value_ranges import bound_sympy
        # Library functionalization removes copy_ and other in-place writes.
        if fragment not in self.normalized:
            self.normalized[fragment] = ep.run_decompositions({})
            if self.canonicalizer is not None:
                self.canonical_matches[fragment] = self.canonicalizer.apply(self.normalized[fragment])
        ep = self.normalized[fragment]
        nodes = list(ep.graph.nodes)
        position = {n: i for i, n in enumerate(nodes)}
        last = {n: max((position[u] for u in n.users), default=position[n]) for n in nodes}
        user_outputs = {n.name for n in next(n for n in nodes if n.op == "output").all_input_nodes}
        if fixed_outputs is not None:
            user_outputs = set(fixed_outputs)
        if len(user_outputs) != 1 and fixed_outputs is None:
            raise ValueError("this model fragment must have one user tensor output")
        refs = {}
        active = {}
        specs = {s.arg.name: s for s in ep.graph_signature.input_specs if hasattr(s.arg, "name")}
        users = 0
        input_aliases = input_aliases or {}
        selected_nodes = [n for n in nodes if n.op == "call_function" and (selected is None or n.name in selected)]
        needed_inputs = {x for n in selected_nodes for x in n.all_input_nodes if x.op == "placeholder"}
        last_root = ""

        def upper(dim):
            if isinstance(dim, int):
                return dim
            result = bound_sympy(dim.node.expr, ep.range_constraints)
            return int(result.upper)  # unbounded dimensions need a real export bound

        def meta(value):
            if isinstance(value, torch.Tensor):
                return dict(shape=[str(d) for d in value.shape], dtype=str(value.dtype),
                            strides=[str(d) for d in value.stride()])
            if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                return dict(scalar=type(value).__name__, expression=str(value))
            return value

        def bytes_for(value):
            if isinstance(value, torch.Tensor):
                return value.element_size() * math.prod(upper(d) for d in value.shape)
            if isinstance(value, (torch.SymInt, torch.SymFloat, int, float)):
                return 8
            if isinstance(value, (torch.SymBool, bool)):
                return 1
            return None

        def allocate(value, n, force=None):
            size = bytes_for(value)
            if size is None:
                return value
            occupied = {slot for slots in active.values() for slot in slots}
            if force is not None:
                slot = force
            else:
                available = [i for i in range(self.reserved, len(self.capacity)) if i not in occupied]
                adequate = [i for i in available if self.capacity[i] >= size]
                if adequate:
                    slot = min(adequate, key=lambda i: self.capacity[i])
                elif available:
                    slot = min(available)
                else:
                    slot = len(self.capacity)
                    self.capacity.append(0)
            self.capacity[slot] = max(self.capacity[slot], size)
            active.setdefault(n, []).append(slot)
            return Port(0, slot)

        def macro(node):
            nonlocal last_root
            paths = [p for p, _ in node.meta.get("nn_module_stack", {}).values() if p]
            root = paths[0].split(".")[0] if paths else ""
            previous_root = last_root
            if root:
                last_root = root
            if self.family == "flash":
                if fragment in {"hc_output", "head"}:
                    return "logits" if fragment == "head" else fragment
                if fragment == "prelude":
                    if root == "embed_tokens" or node.target == torch.ops.aten.repeat.default:
                        return "embedding"
                    return "rotary" if root == "rotary_emb" else "positions_and_mask"
                if root == "mlp":
                    if any(p.startswith("mlp.shared_expert") for p in paths):
                        return "shared"
                    if any(p.startswith("mlp.gate") for p in paths):
                        return "router"
                    if any(p.startswith("mlp.experts") for p in paths):
                        return "routed_experts"
                    return "combine_shared_routed"
                if root == "":
                    return {"ple":"ple","linear_attn":"hc_write","self_attn":"hc_write",
                            "mlp":"combine"}.get(previous_root, "source_guard")
                return {"ple":"ple","attn_hyper_connection":"hc_read",
                        "linear_attn":"gdn","self_attn":"qsa",
                        "mlp_hyper_connection":"hc_read"}.get(root, "unmapped:"+root)
            if fragment in {"embedding", "final_norm", "head"}:
                return {"head": "logits"}.get(fragment, fragment)
            return {"input_layernorm": "input_norm", "linear_attn": "gated_delta",
                    "self_attn": "attention", "post_attention_layernorm": "feed_forward",
                    "mlp": "feed_forward", "": "feed_forward"}.get(root, "unmapped:" + root)

        for n in nodes:
            if n.op == "placeholder":
                if selected is not None and n not in needed_inputs:
                    continue
                value = n.meta.get("val")
                spec = specs[n.name]
                if spec.kind.name in {"PARAMETER", "BUFFER", "CONSTANT_TENSOR"}:
                    scope = "layer" if fragment in {"linear_attention", "full_attention", "indexed_attention"} or fragment.startswith("ple_layer_") else fragment
                    key = scope + ":" + str(spec.target)
                    refs[n] = self.external(1, key, dict(kind=spec.kind.name, target=str(spec.target),
                                                         meta=pytree.tree_map(meta, value)))
                elif isinstance(value, torch.Tensor):
                    if n.name in input_aliases:
                        refs[n] = input_aliases[n.name]
                        if refs[n].kind == 0:
                            self.capacity[refs[n].index] = max(self.capacity[refs[n].index], bytes_for(value))
                    elif users == 0 and fragment not in {"embedding", "prelude"}:
                        refs[n] = Port(0, 0)
                        self.capacity[0] = max(self.capacity[0], bytes_for(value))
                    else:
                        key = ("layer:" if fragment in {"linear_attention", "full_attention"} else fragment + ":") + n.name
                        refs[n] = self.external(3, key, dict(kind="USER_INPUT", meta=meta(value)))
                    users += 1
                else:
                    refs[n] = value
                continue
            if n.op == "output":
                continue
            if selected is not None and n.name not in selected:
                continue
            if n.op != "call_function":
                raise ValueError("unhandled export node type: " + n.op)
            active = {old: slots for old, slots in active.items() if last[old] >= position[n]}
            value = n.meta.get("val")
            force = fixed_outputs.get(n.name) if fixed_outputs is not None else (output_slot if n.name in user_outputs else None)
            if force is not None and not isinstance(value, torch.Tensor):
                raise ValueError("the fragment's exported output must be a tensor")
            refs[n] = pytree.tree_map(lambda v: allocate(v, n, force), value)
            operands = []
            def encode(x):
                if isinstance(x, Port):
                    pair = [x.kind, x.index]
                    if pair not in operands:
                        operands.append(pair)
                    return {"operand": operands.index(pair)}
                if isinstance(x, torch.fx.Node):
                    return encode(refs[x])
                if isinstance(x, (tuple, list)):
                    return [encode(v) for v in x]
                if isinstance(x, dict):
                    return {str(k): encode(v) for k, v in x.items()}
                if isinstance(x, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
                    return {"torch_literal": str(x)}
                if isinstance(x, slice):
                    return {"slice": [encode(x.start), encode(x.stop), encode(x.step)]}
                if isinstance(x, float) and not math.isfinite(x):
                    return {"float": str(x)}
                if isinstance(x, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                    return {"symbol": str(x)}
                if x is None or isinstance(x, (str, int, float, bool)):
                    return x
                raise TypeError("unhandled exported literal: " + type(x).__name__)
            descriptor = dict(version=1, target=str(n.target), macro=macro(n),
                args=encode(n.args), kwargs=encode(n.kwargs), outputs=encode(refs[n]),
                output_meta=pytree.tree_map(meta, value), source=dict(fragment=fragment, node=n.name),
                flow=dict(reads=[x.name for x in n.all_input_nodes], writes=[n.name]),
                phase_output=n.name in user_outputs,
                graph_output=n.name in user_outputs and fragment == "head")
            if "trace_definition" in n.meta:
                descriptor["trace_vocabulary"] = dict(
                    definition=n.meta["trace_definition"],adapter=n.meta["trace_adapter"],
                    execution="CPU reference",native_binding="not installed",
                    contract=n.meta.get("trace_contract",{}))
            if len(operands) > 16:
                raise ValueError("MOSARC01 stage needs more than 16 operands")
            self.stages.append(dict(op=json.dumps(descriptor, separators=(",", ":"), allow_nan=False),
                first=layer, last=layer, every=0, residues=0, segment=0, operands=operands))
        if len(self.capacity) > 64:
            raise ValueError("export liveness needs more than MOSARC01's 64 slots")
        self.fragments[fragment] = dict(functional_nodes=len(nodes),
            range_constraints={str(k): str(v) for k, v in ep.range_constraints.items()},
            output_slot=output_slot, fixed_outputs=fixed_outputs,
            input_aliases={k:[v.kind,v.index] for k,v in input_aliases.items()})
        self.phase += 1


def schema_report(root, exports):
    """Import original schemas; explicitly describe the exact missing ones."""
    import torch
    from adapters import TraceAdapters
    names = {
        "gdn": "gdn_prefill_qk16_v32_d128_k_last",
        "norm": "rmsnorm_h5120",
        "attention": "gqa_ragged_prefill_causal_h8_kv1_d256",
    }
    definitions = {}
    for path in Path(root).glob("definitions/**/*.json"):
        d = json.loads(path.read_text())
        if d["name"] in names.values():
            definitions[d["name"]] = d
    required = set(names.values()) - definitions.keys()
    if required:
        raise ValueError("missing nearest library definitions: " + ", ".join(required))
    params = {}
    for fragment in ["linear_attention", "full_attention"]:
        ep = exports[fragment]
        params[fragment] = {s.target: ep.state_dict[s.target] for s in ep.graph_signature.input_specs if s.kind.name == "PARAMETER"}
    g = params["linear_attention"]
    att = params["full_attention"]
    dim = g["linear_attn.norm.weight"].shape[0]
    value_width = g["linear_attn.out_proj.weight"].shape[1]
    channels = g["linear_attn.in_proj_qkv.weight"].shape[0]
    qk = (channels - value_width) // (2 * dim)
    vh = value_width // dim
    hd = att["self_attn.q_norm.weight"].shape[0]
    qh = att["self_attn.q_proj.weight"].shape[0] // (2 * hd)
    kv = att["self_attn.k_proj.weight"].shape[0] // hd
    norm_nodes = [n for n in exports["linear_attention"].graph.nodes
        if any(p == "input_layernorm" for p, _ in n.meta.get("nn_module_stack", {}).values())]
    return dict(definitions=definitions, cpu_adapters=TraceAdapters.description(), adapters=[
        dict(name="gdn_gva48_k_last", nearest=names["gdn"],
            missing_definition=f"gdn_prefill_qk{qk}_v{vh}_d{dim}_k_last",
            exported_axes=dict(num_q_heads=qk,num_k_heads=qk,num_v_heads=vh,head_size=dim),
            status="source GDN recurrence canonicalized via original exported-core CPU reference; raw-gate Trace composition remains a separate precision variant",
            requirements=["two V32 reference calls plus head packing/cropping cover V48", "preserve source Q/K normalization and record FP32/BF16 beta differences",
                "cache/state adapter would need the specified k-last state orientation"]),
        dict(name="qwen_fp32_offset_weight_rmsnorm", nearest=names["norm"],
            missing_definition="rmsnorm with BF16 stored weight, FP32 (1+weight), multiply before output cast",
            status="matched h5120 offset RMSNorm is canonicalized via canonical.TraceCanonicalizer to the imported CPU Trace adapter; native kernel ABI unchanged",
            nodes=[n.name for n in norm_nodes],
            requirements=["keep FP32 weight addition", "keep FP32 normalized activation multiplication",
                "BF16 effective-weight rounding changes the exported computation"]),
        dict(name="dense_causal_gqa_head256", nearest=names["attention"],
            missing_definition=f"gqa_ragged_prefill_causal_h{qh}_kv{kv}_d{hd}",
            exported_axes=dict(num_qo_heads=qh,num_kv_heads=kv,head_dim=hd),
            status="D256 source core canonicalized to four original Trace head-grouping calls for the original causal mask; arbitrary mask retains original exported CPU core",
            requirements=["four h8/kv1/d256 ragged reference calls; pad/crop head axis only", "ragged causal layout; native cache/state and source precision remain separate",
                "preserve q/k normalization, RoPE and output gate outside the attention core"]),
    ], policy="No unsupported Definition is renamed or emitted as an executable kernel.")


def lower(a):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from arch import mosarc, save
    torch.set_num_threads(1)
    bp = Path(a.bundle)
    bundle = json.loads(bp.read_text())
    if bundle["family"] == "flash":
        return lower_flash(a, bundle, bp)
    exports = {}
    for fragment, entry in bundle["exports"].items():
        exports[fragment] = torch.export.load((bp.parent / entry["nodes"]).with_suffix(".pt2"))
    from canonical import TraceCanonicalizer
    compiler = Compiler()
    compiler.canonicalizer = TraceCanonicalizer(exports["final_norm"], a.definitions, bundle["config"])
    compiler.fragment(exports["embedding"], "embedding", 0, 0)
    for layer, kind in enumerate(bundle["config"]["layer_types"]):
        compiler.fragment(exports[kind], kind, layer, 0)
    last = len(bundle["config"]["layer_types"]) - 1
    compiler.fragment(exports["final_norm"], "final_norm", last, 0)
    compiler.fragment(exports["head"], "head", last, 1)
    buffers = [dict(name=f"tensor_slot_{i}",element=1,dims=[[2,i],[0,1],[0,1]]) for i in range(len(compiler.capacity))]
    mosarc(a.output, compiler.capacity, buffers, compiler.stages)
    report = dict(origin=str(bp), scope=bundle["scope"], independent=True,
        facts_source="exported tensor element sizes, dimensions and liveness (library symbolic bounds)",
        buffers_source="liveness reuse, persistent exported hidden/logits values",
        operands_source="ExportedProgram input signatures and FX args/kwargs/output dataflow",
        canonicalization="matched RMSNorm/GEMM, source GDN cores and mask-aware causal GQA use CPU references; unmatched operations remain ATen",
        canonical_operations=compiler.canonicalizer.calls(compiler.stages),
        canonical_matches_per_fragment=compiler.canonical_matches,
        graph_bytes=Path(a.output).stat().st_size, stages=len(compiler.stages),
        buffer_bytes=compiler.capacity, roles=compiler.roles, fragments=compiler.fragments,
        schemas=schema_report(a.definitions, exports), output=dict(buffer=1),
        limitations=[bundle["scope"],
            "ATen/Trace adapter descriptors are JSON operation names; current native runtime has no interpreter for them.",
            "Explicit graph slot capacities exclude Torch-managed CPU reference temporaries; no native workspace/capacity claim.",
            "Native graph inputs/weights/state/scratch layout is deliberately not borrowed.",
            "No sampling stage is invented after exported logits.",
            "No numerical, quantized or GPU execution equivalence is established."])
    save(a.output + ".json", report)
    print(json.dumps(dict(independent=True, stages=len(compiler.stages),
        buffers=len(compiler.capacity), bytes=report["graph_bytes"])))


def flash_schemas(root, exports):
    import torch
    desired = ["gdn_prefill_qk16_v32_d128_k_last", "rmsnorm_h2048",
               "gqa_paged_prefill_causal_h24_kv4_d128_ps1",
               "trtllm_fp4_block_scale_moe_topk10_e128_h2048_i512", "rmsnorm_h128"]
    definitions = {}
    for path in Path(root).glob("definitions/**/*.json"):
        d = json.loads(path.read_text())
        if d["name"] in desired:
            definitions[d["name"]] = d
    params = {}
    for fragment in ["linear_attention", "indexed_attention"]:
        ep = exports[fragment]
        params[fragment] = {s.target: ep.state_dict[s.target] for s in ep.graph_signature.input_specs if s.kind.name == "PARAMETER"}
    g = params["linear_attention"]; att = params["indexed_attention"]
    hidden = g["linear_attn.in_proj_qkv.weight"].shape[1]
    dim = g["linear_attn.norm.weight"].shape[0]
    width = g["linear_attn.out_proj.weight"].shape[1]
    qk = (g["linear_attn.in_proj_qkv.weight"].shape[0] - width) // (2*dim)
    vh = width // dim
    hd = att["self_attn.q_norm.weight"].shape[0]
    qh = att["self_attn.q_proj.weight"].shape[0] // (2*hd)
    kv = att["self_attn.k_proj.weight"].shape[0] // hd
    experts, twice_inner, expert_hidden = g["mlp.experts.gate_up_proj"].shape
    topks = [n.args[1] for n in exports["linear_attention"].graph.nodes
             if n.op == "call_function" and n.target == torch.ops.aten.topk.default]
    return dict(definitions=definitions, adapters=[
        dict(name="gdn_gva48_k_last", nearest=desired[0],
            missing_definition=f"gdn_prefill_qk{qk}_v{vh}_d{dim}_k_last",
            exported_axes=dict(num_q_heads=qk,num_k_heads=qk,num_v_heads=vh,head_size=dim),
            status="original exported GDN region canonicalized as an explicit port/shape variant; no raw-gate Trace or native binding equivalence"),
        dict(name="flash_indexer_offset_rmsnorm",nearest=desired[4],
            status="original ungrouped h128 source pattern canonicalized to the original Trace CPU reference with FP32 offset weight; grouped h2560 remains ATen"),
        dict(name="flash_grouped_fp32_offset_rmsnorm", nearest=desired[1],
            missing_definition=f"grouped RMSNorm h{hidden}, FP32(1+BF16 weight), multiply before cast",
            exported_axes=dict(hidden_size=hidden,streams=g["attn_hyper_connection.hc_norm.weight"].shape[0]//hidden),
            status="group geometry and FP32 offset weight absent from the nearest schema; original ATen retained"),
        dict(name="flash_qsa_gqa_core256", nearest=desired[2],
            missing_definition=f"QSA indexed prefill h{qh}_kv{kv}_d{hd}",
            exported_axes=dict(num_qo_heads=qh,num_kv_heads=kv,head_dim=hd),
            status="head/KV axes and sparse QSA indexer differ; original ATen and any captured runtime branch guards retained; see bundle capture scope"),
        dict(name="flash_bf16_routed_experts", nearest=desired[3],
            missing_definition=f"IQ3_S MoE e{experts}_h{expert_hidden}_i{twice_inner//2}_topk{topks[0]}",
            exported_axes=dict(num_experts=experts,hidden_size=expert_hidden,intermediate_size=twice_inner//2,top_k=topks[0]),
            status="export uses original library batched_mm BF16 experts; no IQ3_S or equivalent Trace kernel"),
        dict(name="flash_hc_streams", nearest=None,missing_definition="hyper-connection grouped norm, mixing and stream injection",
            status="original library ATen retained"),
        dict(name="flash_ple_ngram",nearest=None,missing_definition="PLE hashed n-grams, group gates and dilated convolution",
            status="original library ATen retained"),
    ], policy="Imported descriptions only; no missing schema is renamed executable support.")


def lower_flash(a, bundle, bp):
    import torch
    # Import the original output class so its library pytree registration is
    # available when torch.export deserializes the TextModel scaffold.
    import transformers.models.qwen4_exp.modeling_qwen4_exp
    from arch import mosarc, save
    exports = {name:torch.export.load((bp.parent/entry["nodes"]).with_suffix(".pt2"))
               for name,entry in bundle["exports"].items()}
    compiler = Compiler()
    compiler.family = "flash"
    from canonical import TraceCanonicalizer
    compiler.canonicalizer = TraceCanonicalizer(exports.get("norm_pattern"),a.definitions)
    scaffold = exports["scaffold"].run_decompositions({})
    compiler.normalized["prelude"] = scaffold
    ns = list(scaffold.graph.nodes)
    def path(n):
        return next((p for p,c in n.meta.get("nn_module_stack",{}).values() if p),"")
    first_layer = next(i for i,n in enumerate(ns) if n.op=="call_function" and path(n).startswith("layers."))
    prefix = {n for n in ns[:first_layer] if n.op=="call_function"}
    boundary = [n for n in ns if n in prefix and any(u not in prefix for u in n.users)]
    ancestry_cache = {}
    def ancestry(n):
        if n not in ancestry_cache:
            ancestry_cache[n] = {str(n.target)} | set().union(*(ancestry(x) for x in n.all_input_nodes))
        return ancestry_cache[n]
    outputs = {}; labels = {}
    for n in boundary:
        value = n.meta.get("val")
        if n.target == torch.ops.aten.repeat.default:
            label = "hidden"; slot = 0
        elif isinstance(value,torch.Tensor) and value.ndim==4:
            label = "attention_mask"; slot = 4
        else:
            functions = ancestry(n)
            candidates = [label for label,target in [("cos","aten.cos.default"),("sin","aten.sin.default")] if target in functions]
            if len(candidates)!=1:
                raise ValueError("unresolved model prelude boundary: "+n.name)
            label = candidates[0]; slot = {"cos":2,"sin":3}[label]
        if label in labels:
            raise ValueError("ambiguous model prelude output: "+label)
        labels[label] = n.name; outputs[n.name] = slot
    if set(labels)!={"hidden","attention_mask","cos","sin"}:
        raise ValueError("model scaffold boundaries differ: "+str(labels))
    compiler.reserved = 2 + len(labels) - 1
    compiler.capacity = [0]*compiler.reserved
    compiler.fragment(scaffold,"prelude",0,0,selected={n.name for n in prefix},fixed_outputs=outputs)
    user_ids = next(s.arg.name for s in scaffold.graph_signature.input_specs if s.kind.name=="USER_INPUT" and hasattr(s.arg,"name"))
    token_role = compiler.role_index[(3,"prelude:"+user_ids)]
    aliases = {"position_embeddings_0":Port(0,outputs[labels["cos"]]),
               "position_embeddings_1":Port(0,outputs[labels["sin"]]),
               "attention_mask":Port(0,outputs[labels["attention_mask"]]),
               "ple_input_ids":Port(3,token_role)}
    ple = {i-1 for i in bundle["config"]["ple_layer_ids"]}
    for layer,kind in enumerate(bundle["config"]["layer_types"]):
        fragment = f"ple_layer_{layer}" if layer in ple else kind
        compiler.fragment(exports[fragment],fragment,layer,0,input_aliases=aliases)
    last = len(bundle["config"]["layer_types"])-1
    compiler.fragment(exports["hc_output"],"hc_output",last,0)
    compiler.fragment(exports["head"],"head",last,1)
    buffers = [dict(name=f"tensor_slot_{i}",element=1,dims=[[2,i],[0,1],[0,1]]) for i in range(len(compiler.capacity))]
    mosarc(a.output,compiler.capacity,buffers,compiler.stages)
    report = dict(origin=str(bp),scope=bundle["scope"],independent=True,
        facts_source="original export tensor sizes and library symbolic bounds",
        buffers_source="actual FX liveness; persistent hidden/logits and prelude boundary values",
        operands_source="export input signatures, FX arguments and source-derived model boundary aliases",
        canonicalization="exact-width offset RMSNorm, original GDN cores and exact-dimension source-dtype GEMM use CPU references; unmatched Flash operations remain ATen",
        canonical_operations=compiler.canonicalizer.calls(compiler.stages),
        canonical_matches_per_fragment=compiler.canonical_matches,
        graph_bytes=Path(a.output).stat().st_size,stages=len(compiler.stages),
        buffer_bytes=compiler.capacity,roles=compiler.roles,fragments=compiler.fragments,
        prelude_boundaries=dict(labels=labels,output_slots=outputs),
        qsa_indexer_capture=bundle.get("qsa_indexer_capture"),
        schemas=flash_schemas(a.definitions,exports),output=dict(buffer=1),
        limitations=[bundle["scope"],
            "QSA pooling uses the guarded original draft capture; it is not an unrestricted sound export, and B1/T8 stays below the2048-token budget." if bundle.get("qsa_indexer_capture") else "QSA complete-block pooling is not exported; sequence8 fails the ordinary library data-dependent branch.",
            "No native graph, ABI, port signature, scratch geometry or host deployment descriptors are borrowed.",
            "Native readbacks, expert groups, JOIN, MTP and cache/state are not invented from the ATen graph.",
            "BF16 logical experts are not native IQ3_S experts; no quantized or numerical/device equivalence.",
            "Explicit slots exclude Torch-managed CPU core temporaries; no native workspace/capacity claim.",
            "JSON ATen/CPU-adapter vocabulary is not installed in the native runtime."])
    save(a.output+".json",report)
    print(json.dumps(dict(independent=True,family="flash",stages=len(compiler.stages),
        buffers=len(compiler.capacity),bytes=report["graph_bytes"])))
