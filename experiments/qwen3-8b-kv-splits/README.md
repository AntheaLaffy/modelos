# Qwen3-8B attention split policy

One-off. The Qwen3-8B native Image was prepared with the 0.6B worker's
two-split attention policy, and its checkpoint weights were retired to save
disk, so the Image cannot be prepared again from source. `rewrite_header.py`
writes the new policy into the existing Image in place: the header's split
field and the manifest's `numerical` record, nothing else.

    python3 experiments/qwen3-8b-kv-splits/rewrite_header.py IMAGE_DIR POLICY_FILE

`POLICY_FILE` holds an original worker command, as `serve/image/native_numerics.py`
reads it. Delete this directory once the 8B result with the new policy is recorded.
