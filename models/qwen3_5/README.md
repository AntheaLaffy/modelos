
`fp8_graph.py` exports exact decode16 FP8 frames from a replayed full-model
graph, using its ELF/SASS live fields and actual quantizer/reset/workspace
witnesses. It emits no device code and never extrapolates another shape.
An explicitly supplied upgrade bank replaces the same operation/shape's old
selection (XMMA/nvjet share the FP8 query); appending it would leave the
runtime's first match selecting the old plan. Other shapes and quantizers
remain separate. Source modules may reuse an existing byte-identical original
container; identity is not inferred from a filename.

The optional `stage_capture` `gdn_state` diagnostic wraps only the first
layer's original decode wrappers. It keeps ordered graph snapshots of the
conv/SSM cache and actual indices before/after, and original convolution and
recurrence outputs. Only the actual selected slot is downloaded after replay;
whole-cache GPU clones remain graph-owned. Client batch row is not a state
slot. Extra snapshots change diagnostic memory/time, never server settings
or model inputs/operations; missing observations stay recorded as missing.
