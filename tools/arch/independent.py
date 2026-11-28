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
        self.roles = {"weights": [], "live": []}
        self.role_index = {}
        self.stages = []
        self.fragments = {}
        self.phase = 0
        self.normalized = {}

    def external(self, kind, key, data):
        group = "weights" if kind == 1 else "live"
        identity = (kind, key)
        if identity not in self.role_index:
            index = len(self.roles[group])
            self.role_index[identity] = index
            self.roles[group].append(dict(index=index, key=key, **data))
        return Port(kind, self.role_index[identity])

    def fragment(self, ep, fragment, layer, output_slot):
        import torch
        from torch.utils import _pytree as pytree
        from torch.utils._sympy.value_ranges import bound_sympy
        # Library functionalization removes copy_ and other in-place writes.
        if fragment not in self.normalized:
            self.normalized[fragment] = ep.run_decompositions({})
        ep = self.normalized[fragment]
        nodes = list(ep.graph.nodes)
        position = {n: i for i, n in enumerate(nodes)}
        last = {n: max((position[u] for u in n.users), default=position[n]) for n in nodes}
        user_outputs = {s.arg.name for s in ep.graph_signature.output_specs if s.kind.name == "USER_OUTPUT"}
        if len(user_outputs) != 1:
            raise ValueError("this model fragment must have one user tensor output")
        refs = {}
        active = {}
        specs = {s.arg.name: s for s in ep.graph_signature.input_specs if hasattr(s.arg, "name")}
        users = 0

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
                available = [i for i in range(2, len(self.capacity)) if i not in occupied]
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
            paths = [p for p, _ in node.meta.get("nn_module_stack", {}).values() if p]
            root = paths[0].split(".")[0] if paths else ""
            if fragment in {"embedding", "final_norm", "head"}:
                return {"head": "logits"}.get(fragment, fragment)
            return {"input_layernorm": "input_norm", "linear_attn": "gated_delta",
                    "self_attn": "attention", "post_attention_layernorm": "feed_forward",
                    "mlp": "feed_forward", "": "feed_forward"}.get(root, "unmapped:" + root)

        for n in nodes:
            if n.op == "placeholder":
                value = n.meta.get("val")
                spec = specs[n.name]
                if spec.kind.name in {"PARAMETER", "BUFFER", "CONSTANT_TENSOR"}:
                    scope = "layer" if fragment in {"linear_attention", "full_attention"} else fragment
                    key = scope + ":" + str(spec.target)
                    refs[n] = self.external(1, key, dict(kind=spec.kind.name, target=str(spec.target),
                                                         meta=pytree.tree_map(meta, value)))
                elif isinstance(value, torch.Tensor):
                    if users == 0 and fragment != "embedding":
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
            if n.op != "call_function":
                raise ValueError("unhandled export node type: " + n.op)
            active = {old: slots for old, slots in active.items() if last[old] >= position[n]}
            value = n.meta.get("val")
            force = output_slot if n.name in user_outputs else None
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
            if len(operands) > 16:
                raise ValueError("MOSARC01 stage needs more than 16 operands")
            self.stages.append(dict(op=json.dumps(descriptor, separators=(",", ":"), allow_nan=False),
                first=layer, last=layer, every=0, residues=0, segment=0, operands=operands))
        if len(self.capacity) > 64:
            raise ValueError("export liveness needs more than MOSARC01's 64 slots")
        self.fragments[fragment] = dict(functional_nodes=len(nodes),
            range_constraints={str(k): str(v) for k, v in ep.range_constraints.items()},
            output_slot=output_slot)
        self.phase += 1


def schema_report(root, exports):
    """Import original schemas; explicitly describe the exact missing ones."""
    import torch
    names = {
        "gdn": "gdn_prefill_qk16_v32_d128_k_last",
        "norm": "rmsnorm_h5120",
        "attention": "gqa_paged_prefill_causal_h24_kv4_d128_ps1",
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
    return dict(definitions=definitions, adapters=[
        dict(name="gdn_gva48_k_last", nearest=names["gdn"],
            missing_definition=f"gdn_prefill_qk{qk}_v{vh}_d{dim}_k_last",
            exported_axes=dict(num_q_heads=qk,num_k_heads=qk,num_v_heads=vh,head_size=dim),
            status="missing exact Definition; original ATen recurrence retained",
            requirements=["value-head axis 32 -> 48", "preserve GVA Q/K replication and L2 norm",
                "cache/state adapter would need the specified k-last state orientation"]),
        dict(name="qwen_fp32_offset_weight_rmsnorm", nearest=names["norm"],
            missing_definition="rmsnorm with BF16 stored weight, FP32 (1+weight), multiply before output cast",
            status="named adapter preserved as exported ATen, not fused into the BF16-weight Definition",
            nodes=[n.name for n in norm_nodes],
            requirements=["keep FP32 weight addition", "keep FP32 normalized activation multiplication",
                "BF16 effective-weight rounding changes the exported computation"]),
        dict(name="dense_causal_gqa_head256", nearest=names["attention"],
            missing_definition=f"gqa_ragged_prefill_causal_h{qh}_kv{kv}_d{hd}",
            exported_axes=dict(num_qo_heads=qh,num_kv_heads=kv,head_dim=hd),
            status="missing exact Definition; exported dense attention and causal-mask port retained",
            requirements=["head_dim 128 -> 256", "dense/paged KV layout adapter absent from this no-cache export",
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
    if bundle["family"] != "q27":
        raise ValueError("independent Q27 lowering precedes Flash")
    exports = {}
    for fragment, entry in bundle["exports"].items():
        exports[fragment] = torch.export.load((bp.parent / entry["nodes"]).with_suffix(".pt2"))
    compiler = Compiler()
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
        canonicalization="ATen retained where exact FlashInfer schema/adapter is missing",
        graph_bytes=Path(a.output).stat().st_size, stages=len(compiler.stages),
        buffer_bytes=compiler.capacity, roles=compiler.roles, fragments=compiler.fragments,
        schemas=schema_report(a.definitions, exports), output=dict(buffer=1),
        limitations=[bundle["scope"],
            "ATen vocabulary descriptors are JSON operation names; current native runtime has no interpreter for them.",
            "Native graph inputs/weights/state/scratch layout is deliberately not borrowed.",
            "No sampling stage is invented after exported logits.",
            "No numerical, quantized or GPU execution equivalence is established."])
    save(a.output + ".json", report)
    print(json.dumps(dict(independent=True, stages=len(compiler.stages),
        buffers=len(compiler.capacity), bytes=report["graph_bytes"])))
