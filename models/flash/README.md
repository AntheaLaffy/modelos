# Flash architecture

`Model::parse` consumes the selected initialized Image through the public
borrowed Directory API. Prompt, Weights, Live and Expert metadata provide the
actual geometry, original modules, formats and state schema. `bind_slot` needs
retained Object leases and fenced Mappings, including the selected bank's
identity; nominal VAs or initial placement alone grant no copy or Commit proof.

Program builders lower original embedding, PLE, HC, GDN, QSA, routing, Rows
and Expert operations into the shared GPU recorder. Qwen and Flash entries
both use `gpu::program::KernelBinding`, retaining their own selected source
identity. No replacement device arithmetic, allocator or owner loop lives here.
H/X flags order cooperating producers; their success and the final Channel
fence remain separate results of the same engine Step. Engine owns scheduling,
CPU work, submission, drainage and canonical publication.

Dependencies are Image views, Memory's schema/Object/Mapping ports, the common
GPU Program and the engine Step contract. Complete prompt/window assembly and
physical Flash activation/serving remain unfinished. The CPU layer consumes
original fenced IDs/weights and current placement, derives its format from
the Image, and emits existing owner Step nodes or runs on the serial owner's
CPU queue. Three original final-layer windows pass all 21 CPU pairs / 53,760
output values bit for bit in a no-GPU guest; the original single-Expert
receipt remains separate. These are no router-arithmetic, AP, GPU-combine or
full Flash-model results; see `docs/reports/cpu-experts.md`.

Run `flash_program`, `flash_binding` and the relevant original-operator Cargo
targets via `os/Cargo.toml`, with the canonical Cargo output directory. Image
encoders have corresponding Python tests under `tests/`. Those command/schema
checks emulate device copies and fences; they do not qualify GPU arithmetic.
