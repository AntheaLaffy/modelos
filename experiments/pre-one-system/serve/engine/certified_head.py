"""Conservative greedy screening: Marlin plus original-row verification.

The original BF16 weights remain the reference. Quantization only supplies an
upper bound; uncertain decisions return None and require the original head.
Non-greedy sampling and requested full logits must always use that head.
"""
import math

import torch

U16 = 2**-8 / (1 - 2**-8)
GAMMA = 1024 * 2**-24 / (1 - 1024 * 2**-24)
COARSE_GAMMA = 4096 * 2**-24 / (1 - 4096 * 2**-24)
EVAL_GAMMA = 16 * 2**-24 / (1 - 16 * 2**-24)


def upper_bound(h, z, residual_norm, quant_norm, weight_norm):
    torch._dynamo.mark_static(h, 1)
    torch._dynamo.mark_static(z, 1)
    hn = torch.linalg.vector_norm(h.float(), dim=-1) * (1 + GAMMA)
    z = z.float()
    error = hn[:, None] * (residual_norm + U16 * quant_norm
                           + COARSE_GAMMA * quant_norm + GAMMA * weight_norm)
    error = error + U16 * z.abs()
    upper = z + error + EVAL_GAMMA * (z.abs() + error)
    return upper.bfloat16().float(), hn


def intervals(values, indices, hn, weight_norm):
    delta = 2 * GAMMA * hn[:, None] * weight_norm[indices]
    delta = delta + EVAL_GAMMA * (values.abs() + delta)
    return (values - delta).bfloat16().float(), (values + delta).bfloat16().float()


def gathered_scores(h, indices, weight):
    torch._dynamo.mark_static(weight, 0)
    torch._dynamo.mark_static(weight, 1)
    torch._dynamo.mark_static(h, 1)
    # Inductor's existing gather/reduction fusion reads original BF16 rows.
    # Products of BF16 operands are exact in FP32; accumulation is bounded
    # separately by intervals(), just as for the cuSPARSE implementation.
    return (weight[indices].float() * h[:, None, :].float()).sum(-1)


def tile_indices(upper):
    torch._dynamo.mark_static(upper, 1)
    local = upper.reshape(len(upper), -1, 128).argmax(-1)
    offset = torch.arange(upper.shape[1] // 128, device=upper.device) * 128
    return (local + offset).contiguous()


def finish(upper, indices, values, hn, weight_norm):
    torch._dynamo.mark_static(upper, 1)
    low, high = intervals(values, indices, hn, weight_norm)
    rounded = values.bfloat16().float()
    best = rounded.amax(-1, keepdim=True)
    winner = torch.where(rounded == best, indices, 2**31 - 1).amin(-1)
    position = (indices == winner[:, None]).to(torch.int32).argmax(-1)
    lower = low.gather(1, position[:, None]).squeeze(1)
    refined = upper.scatter(1, indices, high)
    refined = refined.scatter(1, winner[:, None], -torch.inf)
    row = torch.arange(upper.shape[1], device=upper.device)
    possible_challenger = (refined > lower[:, None]) | (
        (refined == lower[:, None]) & (row[None, :] < winner[:, None]))
    # Export partial reductions so Inductor cannot collapse the entire 151936
    # vocabulary into one long CTA reduction. The caller performs the small
    # final reduction; the certificate itself is unchanged.
    return winner, possible_challenger.reshape(len(upper), -1, 128).any(-1)


class CertifiedHead:
    def __init__(self, weight, compile_bounds=True, bits=4, selected_backend='sddmm', selection='topk'):
        assert weight.dtype == torch.bfloat16 and weight.shape == (151936, 1024)
        assert not torch.cuda.is_current_stream_capturing()
        from sglang.srt.layers.quantization.marlin_utils import (
            marlin_make_workspace, scalar_types, verify_marlin_supported)
        from sglang.test.test_marlin_utils import marlin_quantize
        from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm

        self.weight = weight
        self.device = weight.device
        assert selected_backend in ('sddmm', 'gather')
        self.selected_backend = selected_backend
        assert selection in ('topk', 'tilemax')
        self.selection = selection
        self.verification_bytes = 4 if selected_backend == 'sddmm' else 2
        self.vocab, self.width = weight.shape
        assert bits in (4, 8)
        self.qtype = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128
        verify_marlin_supported(self.qtype, 128)
        self.gemm = gptq_marlin_gemm
        # Reuse the upstream quantizer and Marlin packing; no CUDA kernel is
        # authored here. Keep CPU temporaries out of the static GPU KV budget.
        with torch.device('cpu'):
            original = weight.detach().cpu().T.contiguous()
            reference, packed, scales, gidx, perm, _ = marlin_quantize(
                original, self.qtype, 128, False)
            norms = [torch.empty(self.vocab, dtype=torch.float64) for _ in range(3)]
            for lo in range(0, self.vocab, 4096):
                w = original[:, lo:lo + 4096].double()
                q = reference[:, lo:lo + 4096].double()
                for out, data in zip(norms, (w - q, q, w)):
                    out[lo:lo + w.shape[1]] = torch.linalg.vector_norm(data, dim=0) * (1 + 1e-12)
            upward = [torch.nextafter(n.float(), torch.full_like(n.float(), torch.inf)) for n in norms]
        self.packed = packed.to(self.device)
        self.scales = scales.to(self.device)
        self.gidx = gidx.to(self.device)
        self.perm = perm.to(self.device)
        self.residual_norm, self.quant_norm, self.weight_norm = [n.to(self.device) for n in upward]
        self.workspace = marlin_make_workspace(self.device)
        # SDDMM reads only selected rows. FP32 operands preserve the original
        # BF16 numbers exactly and use an explicit FP32 accumulation bound.
        self.weight32 = weight.float() if selected_backend == 'sddmm' else None
        self.coarse_bytes = (self.packed.numel() * self.packed.element_size()
                             + self.scales.numel() * self.scales.element_size()
                             + sum(n.numel() * n.element_size() for n in upward))
        self.full_bytes = weight.numel() * weight.element_size()
        self.upper = upper_bound
        self.finish = finish
        self.interval = intervals
        self.gather = gathered_scores
        self.tile_indices = tile_indices
        if compile_bounds:
            opts = {'triton.cudagraphs': False}
            self.upper = torch.compile(upper_bound, dynamic=True, fullgraph=True, options=opts)
            self.finish = torch.compile(finish, dynamic=True, fullgraph=True, options=opts)
            self.interval = torch.compile(intervals, dynamic=True, fullgraph=True, options=opts)
            self.gather = torch.compile(gathered_scores, dynamic=True, fullgraph=True, options=opts)
            self.tile_indices = torch.compile(tile_indices, dynamic=True, fullgraph=True, options=opts)
        self.reset_stats()
        self.graphs = {}

    def reset_stats(self):
        self.stats = {'calls': 0, 'certified_calls': 0, 'sequences': 0,
                      'possible_rows': 0, 'verified_rows': 0,
                      'full_fallback_calls': 0, 'full_fallback_sequences': 0,
                      'logical_weight_read_bytes': 0}

    def selected_scores(self, h, indices):
        if self.selected_backend == 'gather':
            return self.gather(h, indices, self.weight)
        batch, count = indices.shape
        crow = torch.arange(batch + 1, dtype=torch.int32, device=h.device) * count
        mask = torch.sparse_csr_tensor(
            crow, indices.reshape(-1).to(torch.int32),
            torch.zeros(batch * count, device=h.device, dtype=torch.float32),
            size=(batch, self.vocab), check_invariants=False)
        return torch.sparse.sampled_addmm(
            mask, h.float(), self.weight32.T, beta=0.0).values().view(batch, count).clone()

    def predict(self, h):
        assert h.dtype == torch.bfloat16 and h.ndim == 2 and h.shape[1] == self.width
        batch = len(h)
        self.stats['calls'] += 1
        self.stats['sequences'] += batch
        self.stats['logical_weight_read_bytes'] += self.coarse_bytes
        coarse = self.gemm(
            h.contiguous(), None, self.packed, self.scales, None, None,
            self.gidx, self.perm, self.workspace, self.qtype,
            batch, self.vocab, self.width, is_k_full=True,
            use_atomic_add=False, use_fp32_reduce=True)
        upper, hn = self.upper(h, coarse, self.residual_norm, self.quant_norm, self.weight_norm)
        initial = coarse.topk(64, dim=-1).indices
        initial_values = self.selected_scores(h, initial)
        low, _ = self.interval(initial_values, initial, hn, self.weight_norm)
        incumbent = low.amax(-1)
        counts = (upper >= incumbent[:, None]).sum(-1).tolist()
        self.stats['possible_rows'] += sum(counts)
        cap = max(64, 2**math.ceil(math.log2(max(max(counts), 1))))
        self.stats['verified_rows'] += 64 * batch
        self.stats['logical_weight_read_bytes'] += 64 * batch * self.width * self.verification_bytes
        # Avoid verifying a fixed-capacity batch that already exceeds the
        # original head's byte cost. This is an algorithmic fallback, never an
        # accuracy threshold or a weakened token gate.
        if cap > self.vocab or self.coarse_bytes + (64 + cap) * batch * self.width * self.verification_bytes >= self.full_bytes:
            return self.fallback(batch)
        indices = upper.topk(cap, dim=-1).indices
        values = self.selected_scores(h, indices)
        self.stats['verified_rows'] += cap * batch
        self.stats['logical_weight_read_bytes'] += cap * batch * self.width * self.verification_bytes
        winner, challengers = self.finish(upper, indices, values, hn, self.weight_norm)
        certified = ~challengers.any(-1)
        if not bool(certified.all().item()):
            return self.fallback(batch)
        self.stats['certified_calls'] += 1
        return winner

    def fallback(self, batch):
        self.stats['full_fallback_calls'] += 1
        self.stats['full_fallback_sequences'] += batch
        self.stats['logical_weight_read_bytes'] += self.full_bytes
        return None

    def predict_fixed(self, h):
        """Same certificate, fixed work in a CUDA Graph; uncertainty still falls back."""
        batch = len(h)
        # A bounded selected-row budget, not an accuracy threshold. The full
        # upper-bound check is mandatory, including for unselected rows.
        cap = self.vocab // 128 if self.selection == 'tilemax' else {1: 8192, 4: 4096, 16: 1024}[batch]
        key = (batch, cap)
        if key not in self.graphs:
            static_h = h.clone()

            def compute():
                coarse = self.gemm(
                    static_h, None, self.packed, self.scales, None, None,
                    self.gidx, self.perm, self.workspace, self.qtype,
                    batch, self.vocab, self.width, is_k_full=True,
                    use_atomic_add=False, use_fp32_reduce=True)
                upper, hn = self.upper(static_h, coarse, self.residual_norm,
                                       self.quant_norm, self.weight_norm)
                indices = self.tile_indices(upper) if self.selection == 'tilemax' else upper.topk(cap, dim=-1).indices
                self.last_selected = indices
                values = self.selected_scores(static_h, indices)
                winner, challengers = self.finish(upper, indices, values, hn, self.weight_norm)
                return winner, ~challengers.any()

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    compute()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = compute()
            self.graphs[key] = (graph, static_h, output)
        graph, static_h, (winner, certified) = self.graphs[key]
        self.stats['calls'] += 1
        self.stats['sequences'] += batch
        self.stats['verified_rows'] += cap * batch
        self.stats['logical_weight_read_bytes'] += self.coarse_bytes + cap * batch * self.width * self.verification_bytes
        static_h.copy_(h)
        graph.replay()
        if not bool(certified.item()):
            return self.fallback(batch)
        self.stats['certified_calls'] += 1
        return winner.clone()
