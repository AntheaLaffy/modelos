# SPDX-License-Identifier: MIT
"""Library FX pattern replacement backed by an imported Trace CPU adapter."""
import copy
import collections
import json
import torch
from torch.fx import subgraph_rewriter
from adapters import TraceAdapters

_LIBRARY = None


@torch.library.custom_op("modelos_trace::qwen_offset_rmsnorm", mutates_args=(), device_types="cpu")
def qwen_offset_rmsnorm(hidden: torch.Tensor, stored_weight: torch.Tensor) -> torch.Tensor:
    if _LIBRARY is None:
        raise RuntimeError("configure the Trace reference dataset before CPU execution")
    return _LIBRARY.qwen_offset_rmsnorm(hidden, stored_weight)


@qwen_offset_rmsnorm.register_fake
def _fake_rmsnorm(hidden, stored_weight):
    return torch.empty_like(hidden)


class RMSCanonicalizer:
    def __init__(self, pattern_export, definitions):
        global _LIBRARY
        self.library = TraceAdapters(definitions)
        _LIBRARY = self.library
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

    def apply(self, exported):
        replacements = subgraph_rewriter.replace_pattern_with_filters(
            exported.graph_module,self.pattern,self.replacement,match_filters=[self.compatible])
        for replacement in replacements:
            original = replacement.nodes_map[self.output]
            for node in replacement.replacements:
                if node.op=="call_function" and node.target==torch.ops.modelos_trace.qwen_offset_rmsnorm.default:
                    node.meta = dict(original.meta)
                    node.meta["trace_definition"] = TraceAdapters.RMS
                    node.meta["trace_adapter"] = "qwen_fp32_offset_weight_rmsnorm"
        exported.graph_module.graph.lint()
        exported.graph_module.recompile()
        return len(replacements)

    @staticmethod
    def calls(stages):
        counts=collections.Counter()
        for stage in stages:
            descriptor=json.loads(stage["op"])
            contract=descriptor.get("trace_vocabulary")
            if contract:
                counts[contract["definition"]]+=1
        return dict(counts)
