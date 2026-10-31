# Related work

The detailed literature audit lives together under [research/](research/README.md).
Start with its evidence convention and scoped findings; a literature result
does not establish ModelOS performance or target-hardware acceptance.

- [Research summary](research/README.md) — primary-source findings, proposed
  design refinements and explicitly missing evidence.
- [Competitor and precedent matrix](research/competitors.md) — mechanisms,
  evaluated hardware, actual baselines, scoped numbers and artifact status.
- [Motivation numbers](research/motivation-numbers.md) — launch/decode,
  interference, memory, startup and isolation evidence with timing boundaries.
- [Implementation feasibility](research/feasibility.md) — backend portability,
  NVIDIA interfaces, Rust, handoff and platform dependencies.
- [Own prior work](research/prior-work-bpf-gpu-server.md) — bounded results and
  lessons from bpf-gpu-server.
- [Seed taxonomy](research/related-work.md) — the original 2026-10-31 category
  table, retained with its verification labels; consult the detailed audit
  for later qualifications.

The [design](design.md) derives from the governing
[operator instructions](user-instruction.md). Original conversation material
stays under [references/](references/chatgpt-2026-10-30-unified-memory-inference.md),
separate from the research lane's source-checked analysis.
