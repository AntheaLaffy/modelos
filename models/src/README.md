# Runtime model adapters

`activation::FACTORY` constructs the selected model in Image-owned charged
storage. Qwen3 has one native forward and parameter path for both 0.6B and
8B; Flash owns its own recurrence, state schema and Expert composition.

The public interface is that factory and the model Program builders. The
executable passes the factory to the OS entry. Models implement the OS model
activation/runtime traits; Image owns resource allocation and fences, and
the original Instance owns scheduling, admission and Commit.

Dependencies are the OS Image, Memory and GPU/Program contracts. The native
serving adapters retain their allocation and execution owners in the OS.
On Linux, `linux::run` reads the same hybrid or Flash Image, binds the production
serving Binding and Request broker, and drives the original Instance owner.
Its CUDA Device records original kernels at seal, launches on the owner's Step,
and returns fenced output to the shared Runtime retirement and Memory Commit.
The hybrid target, draft, acceptance and promotion use the same recipe and
retirement on both devices. The vendor driver manages allocation residency in
GPU and host RAM. The shared preparation's shape cache retains CUDA graph keys
and COPY bindings; the cache ordinal is the CUDA key. Each replay updates the
actual COPY nodes as rows and causal index lengths change. The one leased slot keeps kernel address ports stable.
The RQ5 stock
guest worker is `eval/linux_image.py`, built through the `linux-image` example;
its one shared library replaces `core/mtp-build/linux-image.so`.
Its freeze uses the canonical Flash record producer on the same sole Image path.
Flash binds the same activation frame, Walk queues, RAM tier, source reader and
Program composer to pinned UVA storage, file reads and vendor graph nodes.
Its CPU workers use the original production math, linked with `linux-vendor`;
`kernels/capture/cpu.py --linux` builds its one position-independent object.
The suite records each model's token timing and execution counters separately;
unobserved fields stay absent. Host probes do not supply device measurements.

Run `qwen_native_program` and affected Flash/Program targets via
`models/Cargo.toml`, with the canonical Cargo target. CPU fixtures emulate
device math/fences. Real guest records qualify only their actual artifacts;
see `docs/reports/native-request.md` for the two model sizes.
