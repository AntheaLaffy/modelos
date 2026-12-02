
`fp8_graph.py` exports exact decode16 FP8 frames from a replayed full-model
graph, using its ELF/SASS live fields and actual quantizer/reset/workspace
witnesses. It emits no device code and never extrapolates another shape.
An explicitly supplied upgrade bank replaces the same operation/shape's old
selection (XMMA/nvjet share the FP8 query); appending it would leave the
runtime's first match selecting the old plan. Other shapes and quantizers
remain separate. Source modules may reuse an existing byte-identical original
container; identity is not inferred from a filename.

`mtp_image.py` prepares a small metadata preview from the current sole Image
and the original MTP source recording. It appends the 19 original tensor views
and their 13 physical extents, preserves existing Program IDs, and reuses
byte-identical original containers/entries. Private schema version three binds
15 projection recipes, the int32 embedding/two-norm/concat entry, BF16
single-position rotary entry and target fused GDN verification entry. The
Rust MTP binding checks each recipe against its actual Program factory and
mapped tensor shape; the embedding and NVFP4 readout remain the main model's.
The preview writes only metadata receipts and original module paths, never a
second Image or an update to the current Image. Native head/state/output
integration remains in progress; these bindings and host relocation checks
are not native MTP inference or performance evidence.

MTP State geometry reserves positive canonical GDN slots, two candidate
recurrent banks, compact convolution histories, draft KV and hidden/proposal
rows in the same owner-charged pool. Its Snapshot codec saves canonical
recurrence/convolution, MTP KV through the penultimate prefix token and true
target last hidden; the next-token-dependent MTP tail is rebuilt on restore.
The ordinary schema's layout and Snapshot codec remain unchanged.

`acceptance.py DIRECTORY MODULE --receipt PATH` appends the unchanged SGLang
VerifyTreeGreedy specialization to the sole Image in place, under both
canonical build leases. Existing weights, schema and Program IDs stay fixed.
The header is published after the module and directory fsync; the receipt
records the inode and extents. The runtime consumes this entry directly.
