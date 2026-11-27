"""Active KV block checkpoints; transfer completion precedes publication.

Block regions are native byte views, not a read of the full elastic VA range.
Physical GPU execution and capacity remain separate from CPU block tests.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Checkpoint:
    computed_tokens: int
    rows: tuple[int, ...]
    buffers: dict
    generation: int


def block_regions(config, caches):
    """Resolve native KV placements to unique [block, byte] tensor views."""
    import torch
    regions, seen = {}, set()
    for placement in config.kv_cache_tensors:
        name = next(n for n in placement.layers if n in caches)
        sample = caches[name]
        raw = torch.empty(0, dtype=torch.uint8, device=sample.device).set_(
            sample.untyped_storage())
        span = config.num_blocks * placement.block_stride
        starts = ([placement.offset + i * placement.layer_stride
                   for i in range(len(placement.layers))]
                  if placement.layer_stride >= span else [0])
        for start in starts:
            region = raw.narrow(0, start, span).view(config.num_blocks, placement.block_stride)
            key = (str(region.device), region.data_ptr(), tuple(region.shape))
            if key not in seen:
                seen.add(key)
                regions[f'{name}:{start}'] = region
    return regions


class KVBlockStore:
    def __init__(self, regions, block_size, synchronize, copy_row=None):
        self.regions = regions
        self.block_size = block_size
        self.synchronize = synchronize
        self.copy_row = copy_row or (lambda dst, src: dst.copy_(src, non_blocking=False))
        self.checkpoints = {}
        self._generation = 0

    @property
    def payloads(self):
        if not self.checkpoints:
            return {}
        return max(self.checkpoints.values(),key=lambda c:c.generation).buffers

    def capture(self, entries, retain=None):
        # One physical block may back several requests sharing a prefix.
        blocks, indices, checkpoints = [], {}, {}
        for request_id, tokens, request_blocks in entries:
            count = (tokens + self.block_size - 1) // self.block_size
            if tokens < 0 or count > len(request_blocks):
                raise ValueError('Checkpoint needs every computed KV block')
            rows = []
            for block in request_blocks[:count]:
                if block not in indices:
                    indices[block] = len(blocks)
                    blocks.append(block)
                rows.append(indices[block])
            checkpoints[request_id] = (tokens, tuple(rows))
        # Publish only a complete new generation. On failure the old one stays.
        self.synchronize()
        payloads = {}
        for name, region in self.regions.items():
            cpu = region.new_empty((len(blocks), region.shape[1]), device='cpu',
                                   pin_memory=region.device.type == 'cuda')
            for row, block in enumerate(blocks):
                self.copy_row(cpu[row], region[block])
            payloads[name] = cpu
        self.synchronize()
        retained = ({key:value for key,value in self.checkpoints.items() if key in retain}
                    if retain is not None else {})
        self._generation += 1
        retained.update({key:Checkpoint(value[0],value[1],payloads,self._generation)
                         for key,value in checkpoints.items()})
        self.checkpoints = retained
        return {key:value.computed_tokens for key,value in retained.items()}

    def restore(self, request_id, destination_blocks):
        checkpoint = self.checkpoints[request_id]
        if len(destination_blocks) < len(checkpoint.rows):
            raise ValueError('Resume needs every checkpoint destination block')
        for name, region in self.regions.items():
            for cpu_row, block in zip(checkpoint.rows, destination_blocks):
                self.copy_row(region[block], checkpoint.buffers[name][cpu_row])
        # The connector may announce ready only after this completes.
        self.synchronize()

    def discard(self, request_ids):
        for request_id in request_ids:
            self.checkpoints.pop(request_id, None)
