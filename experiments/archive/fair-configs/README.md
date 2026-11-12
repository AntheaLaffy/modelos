# Loose fair-scene configs, archived

These 33 files lived in `/workspaces/core/fair/` and produced results lines that
the design and plan cite. The ones behind paper claims were migrated into
`bench/experiments/<claim>/` (with `{data:}` keys instead of absolute paths);
the rest are here unchanged as history, per operator quote 232 ("nothing is
deleted").

Migrated into `bench/`: flash-sharegpt-scene, flash-sharegpt-c4-scene,
flash-qwen-sharegpt-strata-scene, flash-qwen-sharegpt-lru-scene,
result1-linux-sharegpt, strata-sharegpt-1, strata-sharegpt-c4,
qwen4-trace-hour (corpus), policy-knob-scene (as the policy-knob experiment).

Still loose here: the x86 prompt scenes (history after the distinct-prompt
corpora replaced them), the flash-qwen-idle/light/resident scenes (diagnostics),
strata-x86-profile, and the corpus generators.
