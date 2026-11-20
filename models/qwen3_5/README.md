
`fp8_graph.py` exports exact decode16 FP8 frames from a replayed full-model
graph, using its ELF/SASS live fields and actual quantizer/reset/workspace
witnesses. It emits no device code and never extrapolates another shape.
An explicitly supplied upgrade bank replaces the same operation/shape's old
selection (XMMA/nvjet share the FP8 query); appending it would leave the
runtime's first match selecting the old plan. Other shapes and quantizers
remain separate. Source modules may reuse an existing byte-identical original
container; identity is not inferred from a filename.
