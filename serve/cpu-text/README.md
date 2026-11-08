# Production CPU text component

The one image builds this component from its current sources through:

```sh
./modelos build --out /var/tmp/modelos-build
```

The image is `arch/x86/boot/bzImage` under that output. Its `build-done.json`
names the paired disk and compiled text outputs by fixed paths and producing commits.
The same image boots without a GPU for the CPU fixture; it has no Linux TCP
text gateway. Current use and shared gates are in [the test plan](../../docs/test-plan.md).

Hugging Face tokenizers0.23.2 supplies the BPE encoder and streaming/full decoder;
the model's existing tokenizer.json is an input asset. Rust builds to Wasm, then
WABT1.0.36 generates native C with explicit memory bounds. The role binding uses
reserved, capacity-checked linear/table memory and leaves the per-core FPU enabled.
The tokenizer algorithm and vocabulary are unchanged. The standalone component
build script is an internal build helper and also emits a host control library;
it is not another ModelOS image or deployment command.

HTTP JSON uses the pinned serde/serde_json implementation. SSE serialization
borrows each Request's accumulated IDs/text and writes through a slice-backed
Cursor into the bridge's existing bounded buffer. It creates no intermediate
JSON Value or serialized Vec per token. Cumulative per-token snapshots, terminal
length/abort reasons, escaping and explicit Request drop remain the protocol.
A capacity error is returned before the bridge copies any failed result.

One encoder instance owns BPE scratch storage; one owner instance owns Request
IDs, decoders and SSE state. Each has a separate bounded linear region, table
region and WABT call-depth guard, while sharing the compiled algorithm. There is
no native TLS or task context. The generated-code wrapper binds the existing
call-depth guard to its instance; it does not disable the guard or edit WABT.

The encoder produces a wire result with no live IDs. After its CPU Op fences,
the owner validates every row and all ID credit, then adopts the result in one
transaction. Event serialization and Request drop can continue while another
encode runs. The encoding connection's input/wire buffers remain owned by that
Op until completion. Profile reads/resets still wait for the encoder fence;
the component totals add separate encoder/owner work and are not an exclusive
pipeline decomposition. Each instance permits512MiB linear and4MiB table
capacity; the Image reserves and the loader validates their combined extents.

Generated C, Wasm, objects and Cargo data stay under the caller's output/cache.
`MODELOS_TEXT_CARGO_HOME`, `MODELOS_TEXT_TMPDIR` and `MODELOS_TEXT_TOOLCHAIN`
select prepared caches/tools without changing the model or guest setup.
The canonical build supplies these paths and never imports the old frozen AOT
object instead of compiling current sources.

[Historical preparation counts and Linux bindings](../../experiments/pre-one-system/cpu-text-README.md)
retain their original qualification only. Old binding sources still needed to
rebuild the pinned control remain frozen until final retirement; they are not
current ModelOS installation paths. Keep the allowed stock-Linux baseline tools.

Upstream code retains its licenses and attribution:
[Hugging Face tokenizers](https://github.com/huggingface/tokenizers) and
[WABT](https://github.com/WebAssembly/wabt/tree/1.0.36/wasm2c).

The old Linux-task/socket bindings and standalone linker are historical source
in `experiments/pre-one-system/serve/cpu-text/`. They cannot be combined with
the current two-context AOT object. Only `./modelos build` links the role image.

The model API in `bridge.h` accepts caller-owned metadata instead of using a
model-count table. Each model owns its encoder/owner modules, BPE vocabulary,
Request IDs, decoder state, Wasm heaps, tables and call-depth guards. Kernel
activation supplies disjoint model-object linear/table regions; the legacy
default uses the existing reserved regions. Initialization is serialized;
later encode and owner Ops operate on their model's independent descriptors.
After CPU/network users fence, close still refuses live Request IDs. Explicit
drop after terminal network cleanup permits module destruction and caller
retirement of the RAM objects. The default entrypoints remain compatibility
wrappers around the default model. This API alone does not register a second
GPU provider or route its HTTP requests.
