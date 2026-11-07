#!/usr/bin/env python3
"""Rebuild generic bindings from compiled Image metadata,not evidence trees.

Reuse the existing installer. Its raw-capture resource-rebinding phase is
unnecessary here:the Image already contains the typed resource catalog and
GPU mapping table. No GPU instructions/arguments are synthesized.
"""

import json
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def state(root):
    family = json.loads((root / "family.json").read_text())
    handles = {b["allocation"]: b["memory"] for b in family["bindings"]}
    text = (root / "state-data.h").read_text()
    m = re.search(
        r"static const struct state_mapping state_mappings\[\]\s*=\s*\{(.*?)\};", text, re.S
    )
    assert m, "Missing compiled mapping table"
    rows = []
    for body in re.findall(r"\{([^{}]*)\}", m[1]):
        values = [int(re.sub(r"[uUlL]+$", "", v.strip()), 0) for v in body.split(",") if v.strip()]
        assert len(values) == 4, values
        allocation, va, bytes_, offset = values
        rows.append(dict(memory=handles[allocation], va=va, bytes=bytes_, offset=offset))
    assert len(rows) == family["mappings"], (
        "Compiled mapping count",
        len(rows),
        family["mappings"],
    )
    return dict(gpu_mappings=rows)


def install(image, root, src, out):
    root.mkdir(exist_ok=True)
    for name in ["family.json", "state-data.h", "text-reference.json"]:
        if (image / name).exists():
            shutil.copyfile(image / name, root / name)
    for name, target in [("memory.bin", image / "memory.bin"), ("linux", src), ("native", out)]:
        p = root / name
        p.unlink(missing_ok=True)
        p.symlink_to(target.resolve())
    (root / "capture").mkdir(exist_ok=True)
    shutil.copyfile(image / "capture/streams.json", root / "capture/streams.json")
    # Only a full-RM initialization recorder is installed here, never a service.
    # All typed layouts come from the same compiler used by the role image.
    import sys

    sys.path.insert(0, str(REPO))
    from serve.image.programs import generate

    target = out / "init/modelos_l1"
    target.mkdir(parents=True, exist_ok=True)
    layout = generate(root, target, state(root))
    shutil.copyfile(root / "state-data.h", target / "state-data.h")
    for name in ["engine.h", "backend.h"]:
        shutil.copyfile(
            REPO / "serve/gpu-l1/generic" / name,
            target / ("generic-engine.h" if name == "engine.h" else name),
        )
    shutil.copyfile(REPO / "serve/core/core.h", target / "core.h")
    shutil.copyfile(REPO / "serve/core/core.h", src / "init/modelos_serve/core.h")
    restore = (REPO / "serve/kernels/image-restore.h").read_text()
    anchor = "static NV_STATUS state_image_restore(struct l1_context *c)"
    assert restore.count(anchor) == 1
    restore = restore.replace(anchor, '#include "generic-engine.h"\n' + anchor)
    restore = restore.replace(
        "status=state_replay_streams(c,source)", "status=generic_attach(c,source)"
    )
    (target / "image-restore.h").write_text(restore)
    # This immutable producer template constructs RM resources only so their
    # bring-up can be recorded. It is not copied into the runtime role kernel.
    replay = Path("/workspaces/kernels/linux/init/modelos_l1/replay.c").read_text()
    anchor = "NV_STATUS modelos_l1_resources(nvidia_stack_t *stack"
    assert replay.count(anchor) == 1
    replay = replay.replace(anchor, '#include "image-restore.h"\n' + anchor)
    anchor = ' L1_TRY("resource-trace",l1_replay(&c,NULL));'
    assert replay.count(anchor) == 1
    replay = replay.replace(anchor, anchor + "\n return state_image_restore(&c);")
    replay = replay.replace(
        "if(op->out==L1_VIRT)c->virt=r->value;",
        "if(op->out==L1_VIRT){c->virt=r->value;return NV_OK;}",
    )
    (src / "init/modelos_l1/replay.c").write_text(replay)
    return layout["batch"]
