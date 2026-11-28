# SPDX-License-Identifier: MIT
"""Named CPU compositions of original FlashInfer Trace reference functions.

No reference implementation is copied or rewritten, and no device code is
registered. These adapters expose explicit packing/dtype contracts for the
canonicalizer; native-runtime dispatch remains separate.
"""
import collections
import ast
import json
from pathlib import Path
import torch


class TraceAdapters:
    RMS = "rmsnorm_h5120"
    GQA = "gqa_ragged_prefill_causal_h8_kv1_d256"
    GDN = "gdn_prefill_qk16_v32_d128_k_last"

    def __init__(self, dataset):
        self.dataset = Path(dataset)
        self.definitions = {}
        self.functions = {}
        self.calls = collections.Counter()
        self.gemm_definitions = {}
        self.rms_definitions = {}
        for path in self.dataset.glob("definitions/**/*.json"):
            definition = json.loads(path.read_text())
            inputs=definition.get("inputs",{})
            axes=definition.get("axes",{})
            plain=(definition.get("op_type")=="gemm" and set(inputs)=={"A","B"}
                and all(inputs[x].get("dtype")=="float16" for x in ["A","B"])
                and inputs["A"].get("shape")==["M","K"]
                and inputs["B"].get("shape")==["N","K"]
                and definition.get("outputs",{}).get("C",{}).get("dtype")=="float16"
                and all(axes.get(x,{}).get("type")=="const" for x in ["N","K"]))
            # Epsilon is fixed by the original reference body, not an input
            # axis. Read its literal along with the schema's width/dtypes.
            rms=(definition.get("op_type")=="rmsnorm" and set(inputs)=={"hidden_states","weight"}
                and axes.get("hidden_size",{}).get("type")=="const")
            if rms:
                eps=[n.value.value for n in ast.walk(ast.parse(definition["reference"]))
                    if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant)
                    and any(isinstance(t,ast.Name) and t.id=="EPS" for t in n.targets)]
                rms=eps==[1e-6]
            if rms:
                self.rms_definitions[axes["hidden_size"]["value"]]=definition["name"]
            if plain:
                self.gemm_definitions[(axes["N"]["value"],axes["K"]["value"])]=definition["name"]
            if plain or rms or definition["name"] in {self.RMS, self.GQA, self.GDN}:
                self.definitions[definition["name"]] = (path, definition)

    def reference(self, name, *args):
        if name not in self.functions:
            path, definition = self.definitions[name]
            namespace = {"__name__": "flashinfer_trace.reference." + name}
            exec(compile(definition["reference"], str(path), "exec"), namespace)
            self.functions[name] = namespace["run"]
        self.calls[name] += 1
        return self.functions[name](*args)

    @torch.no_grad()
    def qwen_offset_rmsnorm(self, hidden, stored_weight, definition=None):
        """Keep FP32(1+BF16 weight), FP32 multiply, then source output cast.

        The original reference accepts float32 tensors and preserves the input
        dtype. This is a widened *reference* ABI, not the base Definition's
        BF16 kernel ABI; native implementation needs an explicit dtype adapter.
        """
        width = stored_weight.numel()
        flat = hidden.reshape(-1, width).float()
        effective_weight = torch.add(stored_weight.float(), 1.0)
        definition=self.rms_definitions[width] if definition is None else definition
        result = self.reference(definition, flat, effective_weight)
        return result.to(hidden.dtype).reshape(hidden.shape)

    @torch.no_grad()
    def grouped_causal_attention(self, q, k, v, qo_indptr, kv_indptr, scale=None):
        """Partition each KV group into <=8 query heads; pad/crop only heads."""
        q_heads, kv_heads, dim = q.shape[1], k.shape[1], q.shape[2]
        if q_heads % kv_heads or dim != 256:
            raise ValueError("the selected Trace adapter needs grouped heads and D256")
        group = q_heads // kv_heads
        scale = dim ** -0.5 if scale is None else scale
        outputs, lses = [], []
        for kv_head in range(kv_heads):
            for first in range(0, group, 8):
                count = min(8, group-first)
                start = kv_head*group+first
                query = q[:, start:start+count]
                query = torch.nn.functional.pad(query, (0,0,0,8-count))
                output, lse = self.reference(self.GQA, query.contiguous(),
                    k[:,kv_head:kv_head+1].contiguous(),
                    v[:,kv_head:kv_head+1].contiguous(), qo_indptr, kv_indptr, scale)
                outputs.append(output[:,:count])
                lses.append(lse[:,:count])
        return torch.cat(outputs, dim=1), torch.cat(lses, dim=1)

    @torch.no_grad()
    def gdn_gva48(self, q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale=None):
        """Use two original V32 references for the three V heads of each Q/K.

        Q/K normalization is the caller's source operation. The reference
        computes FP32 sigmoid(b), not the source's optional BF16-rounded beta.
        Input/output state is the Definition's [N,H,V,K] layout.
        """
        if q.shape[1:] != (16,128) or k.shape[1:] != (16,128) or v.shape[1:] != (48,128):
            raise ValueError("the selected GDN Definition composition is qk16/v48/d128")
        heads = torch.arange(48, device=v.device).reshape(16,3)
        first = heads[:,:2].reshape(-1)
        remainder = heads[:,2].reshape(-1)
        second = remainder.repeat_interleave(2)
        outputs, states = [], []
        for indices in (first, second):
            selected_state = None if state is None else state.index_select(1,indices)
            output, new_state = self.reference(self.GDN, q, k, v.index_select(1,indices),
                selected_state, A_log.index_select(0,indices), a.index_select(1,indices),
                dt_bias.index_select(0,indices), b.index_select(1,indices), cu_seqlens, scale)
            outputs.append(output); states.append(new_state)
        output = torch.empty_like(v)
        output.index_copy_(1,first,outputs[0])
        output.index_copy_(1,remainder,outputs[1][:,::2])
        new_state = torch.empty((states[0].shape[0],48,*states[0].shape[2:]),
            dtype=states[0].dtype, device=states[0].device)
        new_state.index_copy_(1,first,states[0])
        new_state.index_copy_(1,remainder,states[1][:,::2])
        return output, new_state

    @classmethod
    def description(cls):
        return {
            "rmsnorm":{"definition":cls.RMS,"adapter":"qwen_offset_rmsnorm",
                "reference_abi":"FP32 hidden/effective weight/output, then BF16 cast",
                "base_kernel_abi_unchanged":True},
            "attention":{"definition":cls.GQA,"adapter":"grouped_causal_attention",
                "q24_kv4":"4 calls: 6 valid + 2 padded heads per KV",
                "q24_kv2":"4 calls: 8 + 4 valid heads per KV, final group padded"},
            "gdn":{"definition":cls.GDN,"adapter":"gdn_gva48",
                "calls":2,"value_heads":"two per key, then the third duplicated and cropped",
                "state_layout":"N,H,V,K","gate_precision":"original Definition FP32 sigmoid(b)",
                "qk_reference_dtype":"FP32 normalized source values; base BF16 kernel ABI unchanged"},
            "scope":"CPU reference compositions; no native GPU/runtime or source-precision equivalence claim",
        }
