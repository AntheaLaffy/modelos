# Models

Architecture adapters consume the public Image interface. Qwen3 validates its
named tensors against the selected Native Image. Flash borrows the original
Graph directory, Program modules, weights, Live and Expert records. Dimensions,
vocabulary, context, layers and state layouts come from those Images.

The catalog records model identities and producer selections. Native checkpoint
producers embed their declared serving envelope in each Image; the Flash
catalog identifies the existing opaque graph Image without repeating its
geometry. Weights stay outside this checkout and the system boot Image.

The canonical tools/build.py attaches selected immutable model disks. It builds
the sole Rust runtime without baking model facts, C tables or device programs.
Activation/Step submission and retirement are owned by Engine. Binding and CPU
command checks are not evidence of a new boot, GPU arithmetic or serving output.

The Qwen3 Program compiler binds dispatchable entries and callable-only device
functions separately from the actual Native Image. Both use the sole CUBIN
loader and retain their actual mappings. `compile_greedy` links a complete
original forward plus token selection; `compile_forward` links an intermediate
prompt chunk and returns hidden state. The resulting `Compiled` retains the
Image, original Work batch, code dependencies and private staging, and builds
one GPU Op in the existing Engine Step. It does not post, advance KV, publish a
Commit or create another owner loop.

The current compiler admits the Image's 8B FA2 family and the original entry
shape contracts (decode1/16, bounded contiguous/packed queries). General batch
partitioning and long-prompt continuation still belong to the shared Engine;
0.6B and Flash Program builders and real platform upload/readback integration
remain unfinished. CPU-emulated command/fence checks do not qualify serving.
