# Runtime model adapters

The model builders consume admitted Image facts and original mapped tensor/code
views. `activation::FACTORY` implements the OS factory and constructs a checked
Qwen context in Image's exact charged storage. The former architecture-selection
enum is gone. Typed native/paged argument ABIs remain private to their model;
one shared transformer Op composer drives their original kernel lowerings.

The public interface is the factory plus `qwen3` and `flash` Program builders.
The executable passes the factory into the OS entry. Models implement
`os::model::activation::Model` and `os::model::runtime::Runtime`; Image owns
state allocation/fences, and the original Instance owns scheduling and Commit.
No model creates a device transport, allocator or another execution loop.

Dependencies are the OS Image, Memory and GPU/Program contracts. Flash's stage
and CPU layer builders are present; full Flash execution binding is unfinished.
Paged automatic execution currently covers one Request, not the whole envelope.

Run `qwen_native_program`, `qwen_program` and the affected Program suites from
the canonical Cargo target. CPU fixtures emulate device math/fences. Retained
GPU receipts qualify only their recorded artifacts; the new factory/context
port needs its own complete build and first-use confirmation.
