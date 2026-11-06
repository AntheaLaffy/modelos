# Native ModelImage numerical configuration

The retained control's original worker command is preserved at
`/workspaces/serve/dma-account-r2/record/capture-config/command.json`.
It selects `--attention-backend triton` and
`--triton-attention-num-kv-splits 2`. The current accepted stock SGLang command
uses its default FlashInfer backend. These are different numerical configurations.
The baseline commands, VM setup and retained reference remain frozen.

Diagnostic evidence: the current source forward and native OS produce identical
8192-token B64 trajectories. A fresh stock SGLang B64 response also matches
that whole trajectory, while only22 of64 complete streams match the retained
control reference. The retained B1 cases match on both paths. Thus the B64
failure is not explained by an OS-only execution difference. Matching the
current stock worker does not qualify the frozen control gate.

The bounded CUDA diagnostic ran the existing original Triton attention
factories inside the same source-forward CUDA check, with the maximum read
from the preserved command. It accepted no captured launch arguments and changed no serving or baseline
configuration. All64 complete B64 streams (8192 IDs) matched the frozen control. The compiled attention entry
admits eight partitions; the original metadata kernel receives the numerical
configuration's maximum2 and decides actual splits from live lengths and
resources. For uniform B64 lengths near128, that policy chooses one partition;
FlashInfer's current eager plan chooses two.

Proposed input contract: a ModelImage pins its original numerical configuration
and the worker configuration that supplies its exact oracle. Runtime launches,
batch membership, placement and the Step graph remain live owner decisions.
An uncaptured-shape oracle must use that same original numerical configuration.
No alternative baseline or serving profile is needed. The original-policy attention result supports integrating this one numerical
identity into the source serving composition, then requiring retained and
uncaptured native exact gates before qualification. The coordinator owns any protected design update.
