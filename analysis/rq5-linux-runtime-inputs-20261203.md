# RQ5 Linux Image runtime inputs

Run 47227880883, source 94cf51ea0, selected
`rq5-27b-linux-image-sample20` on modelos-lab. The retained result is
`results/bench/20261203T233010Z-94cf51ea0-modelos-lab.json`.
The original artifact and job log were downloaded without changing that result.

The Linux Image library finished its release build in 18.40 seconds. The worker
then recorded `FileNotFoundError(2, 'No such file or directory')`, before any
source-control guest boot log or inference completion receipt. Its inputs
manifest existed. The exception representation did not retain the filename, so
the artifact alone does not identify the missing path within guest preparation.

Input provisioning visited only scene fields. The source-control scene declares
the Image inputs and corpus, but its stock init, stock root, stock kernel and
tokenizer package were implicit dependencies. None appeared in this run's input
inventory. These dependencies now use the existing input transfer before job
submission. The worker uses the stock root's Python with the original tokenizer
package, removing its dependency on the full SGLang Python environment and its
external interpreter installation. The driver, Image, corpus and measurements
remain selected by the existing scene. Worker errors now retain the filename.

Stock root contains directory aliases including `usr/bin/X11 -> .`. The existing
HTML directory transfer cannot infer their targets and would recurse through
them. `python3 -m eval.source_control /tmp/xfer` exports only link metadata to
the existing server's `coordinator/source-control-links.json`; the original
base stays in place. Provisioning preserves these links and resumes interrupted
directory transfers using their unfinished download marker. The metadata for
the current frozen runtime has been published at that endpoint.

A host regression reproduced the missing-template error and the empty original
dependency inventory. After the change, an HTTP fixture transferred all four
runtime inputs and the actual stock preparation generated its initrd and
payload without starting a guest. The original and stock-compatible Python
interpreters produced identical input token IDs for all five corpus requests.
The focused source-control, external guest and job measurement tests passed.

The next scheduled lab RQ5 run must supply the device observation: completed
27B Linux requests, per-token time, CPU cycles, thread counts and interrupt
deltas. No extra device run was dispatched. All original measurements and logs
are retained; this host verification supplies no replacement performance data.
