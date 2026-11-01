# Evidence index

samples.csv contains all12 positive samples; summary.txt has median/ranges,
physical-dump checks and negative rejection. runs.json maps each JSON/log
excerpt to its full raw PVC directory. corrupt.json intentionally has
pass=false: acceptance is rejection before inference, checked by the analyzer.

artifacts.json freezes source/input pins and artifact hashes. Large files
stay under /workspaces/kexec/request-state. checkpoint-8.bin and checkpoint-32.bin
are native QMP dumps of4096-byte header plus58,782,728-byte state, taken after
the timed phase. No memory dump is committed.

The rebuilt-default acceptance is separate from the12 timing samples. Build
identifiers can change image hashes; byte-identical kernels are not claimed.
