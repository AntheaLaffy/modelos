#!/usr/bin/env python3
"""Build one ModelOS image with captured and source-native Step programs."""

import argparse
import atexit
import fcntl
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from serve.offload.prepare import prepare as prepare_offload
from serve.boot.firmware import prepare as prepare_nic_firmware
from serve.image.disk import prepare as prepare_disk, retire_superseded
from serve.image.source import source_tree
from serve.image.native_image import emit_header as emit_native_header, emit_core as emit_native_core, HEADER as NATIVE_HEADER
from serve.image.captured import prepare as prepare_captured
from serve.eval.result import source_identity
from serve.eval.build import state as build_state, reusable, metadata
from serve.image.text import prepare as prepare_text
from serve.eval.memory import Admission, BuildPeak, build_need
from tools.host_client import build as build_client
from tools.paths import paths
from serve.training.lora_state import emit as emit_training_state

os.sched_setaffinity(0, {20, 21, 22, 23})
REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "serve/platform"
p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, default=paths["build"])
p.add_argument("--code-only", action="store_true")
p.add_argument("--catalog", type=Path)
p.add_argument("--inputs", type=Path, default=REPO / "serve/image/inputs.json")
p.add_argument("--linux-source", type=Path, default=os.environ.get("MODELOS_LINUX_SOURCE"))
a = p.parse_args()
# A build writes into a directory of its own and publishes it by switching a link, so a rebuild can never
# overwrite the files a running job was built from. `--out` names the link; the real directory is
# beside it, named for this invocation.
LINK = a.out.absolute()          # the stable name a job and a reader use
if os.environ.get("MODELOS_BUILD_IN_PLACE") == "1":
    OUT = LINK                    # the old behaviour, for a caller that wants it
else:
    OUT = LINK.with_name(LINK.name + ".build-" + str(time.time_ns()))
OUT.mkdir(parents=True, exist_ok=True)
# A waiter owns no memory reservation. Recheck under the output lock so
# simultaneous identical invocations publish only one build.
output_lock = (OUT / ".build.lock").open("a")
fcntl.flock(output_lock, fcntl.LOCK_EX)
image_inputs = json.loads(a.inputs.read_text())
catalog_path=a.catalog or image_inputs.get("catalog") or json.loads((REPO/"serve/image/inputs.json").read_text()).get("catalog")
source_path = Path(a.linux_source or paths["sources"] / "linux").resolve()
def current_build_state():
    return build_state(REPO, a.inputs, catalog_path, source_path)
initial_state = current_build_state()
receipt_path = OUT / "build-done.json"
previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
if reusable(previous, initial_state):
    print(json.dumps(dict(build_reused=True, receipt=str(receipt_path), source_identity=previous["source_identity"])), flush=True)
    raise SystemExit(0)
memory_admission = Admission(build_need, "build").acquire()
atexit.register(memory_admission.release)
# Keep the original source snapshot: Python builder modules are already
# loaded. A change while waiting makes this result ineligible for reuse.
memory_peak = BuildPeak()
atexit.register(memory_peak.finish)
receipt_path.unlink(missing_ok=True)

DATA = OUT / "init/modelos_role"
GPU = DATA / "gpu"
GPU.mkdir(parents=True, exist_ok=True)
tc = paths["toolchain"] / "usr"
os.environ["PATH"] = str(tc / "lib/llvm-19/bin") + ":" + str(tc / "bin") + ":" + os.environ["PATH"]
os.environ["BISON_PKGDATADIR"] = str(paths["toolchain"] / "usr/share/bison")
os.environ["HOSTCFLAGS"] = "-I" + str(tc / "include")
os.environ["HOSTLDFLAGS"] = "-L" + str(tc / "lib/x86_64-linux-gnu")


def run(cmd, **kw):
    subprocess.run(list(map(str, cmd)), check=True,
                   pass_fds=memory_admission.fds, **kw)


pins = dict(
    line.split("=", 1)
    for line in (REPO / "serve/sources.env").read_text().splitlines()
    if line and not line.startswith("#")
)
from serve.image.strata_programs import prepare as prepare_strata_programs
strata_program_payload, strata_program_report = prepare_strata_programs(image_inputs.get("offload_programs"), GPU / "strata-program-data.h")
from serve.image.strata_data import prepare as prepare_strata_data
strata_data_payload, strata_data_report = prepare_strata_data(image_inputs.get("offload_data"), GPU / "strata-data.h")
from serve.image.strata_graphs import prepare as prepare_strata_graphs
strata_graph_report = prepare_strata_graphs(image_inputs.get("offload_graphs"), GPU / "strata-graph-data.h",
                                          programs=image_inputs.get("offload_programs"))
if strata_graph_report and (not strata_data_report or not strata_program_report):
    raise ValueError("Graph frames require their actual data and program inputs")
if strata_graph_report:
    data_identity = json.loads(Path(strata_data_report["manifest"]).read_text())
    program_identity = json.loads((Path(strata_program_report["directory"]) / "image.json").read_text())
    for field in ("source_run", "source_pack"):
        if strata_graph_report[field] != data_identity[field] or strata_graph_report[field] != program_identity[field]:
            raise ValueError("Graph, programs and fresh data must share their actual source")
    live_routing = strata_graph_report.get("live_bindings")
    if live_routing:
        r = live_routing["residency"]
        matches = [(n, bank) for n, bank in enumerate(data_identity["banks"]) if bank["allocation"] == r["allocation"]]
        if len(matches) != 1:
            raise ValueError("Live GPU routing must use a fresh model Tensor")
        n, bank = matches[0]
        if (r["offset"] < 0 or r["bytes"] > bank["backing_bytes"]-r["offset"] or
                not any(a["va"]+r["offset"] == r["va"] for a in bank["aliases"])):
            raise ValueError("Live GPU routing view differs from actual Tensor backing")
        live_routing["bank"] = n
    # Named live roles belong to the actual graph provider, not the generic
    # initializer or its standalone data-only component fixtures.
    from serve.image.strata_data import live_roles
    role_aliases = [(n, alias["va"], bank["backing_bytes"])
                   for n, bank in enumerate(data_identity["banks"]) for alias in bank["aliases"]]
    role_lines, strata_data_report["live_roles"] = live_roles(data_identity, role_aliases)
    with (GPU / "strata-data.h").open("a") as role_header:
        role_header.write("\n".join(role_lines)+"\n")


captured = image_inputs["captured"]
native_boot_selected=image_inputs.get("gpu_path", "auto")=="native"
if native_boot_selected:
    from serve.image.captured import prepare_headers
    from serve.image.native_boot import prepare_program
    from serve.image import native_headers
    # state-data.h and family-data.h feed the compiled generic engine's own
    # tables, so they come from the captured input. bringup-aliases.h is read
    # only when no native context exists, so a native build generates it at
    # the sizes restore.c asserts against those two.
    prepare_headers(captured, GPU)
    import re as _re
    _state = (GPU / "state-data.h").read_text()
    def _count(name):
        # top-level elements of the initializer: nested braces (two per element) must not count
        body = _re.search(r"static const struct \w+ " + name + r"\[\]=\{(.*?)\n\};", _state, _re.S).group(1)
        depth = elements = 0
        for ch in body:
            if ch == "{":
                elements += depth == 0
                depth += 1
            elif ch == "}":
                depth -= 1
        return elements
    (GPU / "bringup-aliases.h").write_text(
        native_headers.bringup_aliases(_count("state_allocations"), _count("state_resources")))
    boot_plan, captured_payload, boot_report=prepare_program(image_inputs["native_boot"], GPU)
else:
    boot_plan, captured_payload, boot_report = prepare_captured(captured, GPU)
from serve.hw.m3.program import hardware_header
bringup = boot_report["named_program"]
hardware_header(bringup["parameters"], GPU / "bringup-parameters.h")
model = image_inputs["native_model"]
model_dir = Path(model["directory"])
model_manifest = json.loads((model_dir / "image.json").read_text())
from serve.image.model_disk import describe as describe_model_disk
model_disk = describe_model_disk(model, model_manifest)
if catalog_path:
    from serve.image.native_image import apply_catalog
    model_manifest=apply_catalog(model_manifest,catalog_path)
emit_native_header(model_manifest, GPU / "native-image-data.h")
# The captured engine reads GENERIC_VOCAB (5ce05ab6). programs.py writes it
# from the logits width of a newly compiled capture; a captured input compiled
# before that carries none, so its copied header takes the Image's own
# vocabulary, the width native-image-data.h publishes as MOS_NATIVE_VOCAB.
from serve.image.native_image import serving_capacity
family_header = GPU / "family-data.h"
if family_header.is_file() and "#define GENERIC_VOCAB " not in family_header.read_text():
    with family_header.open("a") as stream:
        stream.write("#define GENERIC_VOCAB %d\n" % serving_capacity(model_manifest)["vocab"])
training_state = emit_training_state(image_inputs.get("training_state", {}).get("directory"), GPU,
    image_inputs.get("training_state", {}).get("forward"))
if training_state is not None:
    roles = {p["role"] for p in model_manifest["layout"]["programs"]}
    if not {"lora_add_q", "lora_add_v"}.issubset(roles):
        raise ValueError("Initial LoRA state requires the qualified paired-program Image")
with (model_dir / model_manifest["payload"]["file"]).open("rb") as stream:
    model_header = stream.read(NATIVE_HEADER.size)
with (GPU / "native-image-data.h").open("a") as stream:
    if not native_boot_selected:
        stream.write("#define MOS_CAPTURED_KV_SLOTS (64U*1152U+1U)\n")
    stream.write(f"static const u8 native_expected_header[{NATIVE_HEADER.size}]={{" + ",".join(map(str, model_header)) + "};\n")
# The source cache is shared by system and CI builds. Hold this through the
# complete build so another builder cannot update HEAD under an active make.
source_path.parent.mkdir(parents=True, exist_ok=True)
source_lock = (source_path.parent / ("." + source_path.name + "-build.lock")).open("a")
fcntl.flock(source_lock, fcntl.LOCK_EX)
# The role wake protocol is maintained in the one ModelOS repository. Apply
# its source patch only under the existing source lock; an interrupted build's
# identical patch can be reversed before checking the pinned dependency.
role_patch = REPO / "kernel/role/idle.patch"

def restore_role_source():
    if source_path.exists() and subprocess.run(
        ["git", "-C", str(source_path), "apply", "--reverse", "--check", str(role_patch)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0:
        run(["git", "-C", source_path, "apply", "--reverse", role_patch])

restore_role_source()
SRC = source_tree(
    a.linux_source or paths["sources"] / "linux",
    pins,
    explicit=a.linux_source is not None,
)
run(["git", "-C", SRC, "apply", role_patch])
atexit.register(restore_role_source)
# Both consumers share the owner ABI and the paired producer's owned resources.
(GPU / "generic-engine.h").write_text('#include "' + str(REPO / "serve/gpu-l1/generic/engine.h") + '"\n')
(GPU / "core.h").write_text((REPO / "serve/core/core.h").read_text())
(GPU / "production.c").write_text('#include "' + str(HERE / "restore.c") + '"\n')
for name, path in [
    ("boot", REPO / "serve/hw/m3/boot.c"),
    ("owner", REPO / "serve/core/http-owner.c"),
    ("text", HERE / "text.c"),
    ("image", HERE / "image.c"),
    ("service", HERE / "service.c"),
    ("engine", REPO / "serve/core/engine.c"),
]:
    (GPU / (name + ".c")).write_text('#include "' + str(path) + '"\n')
shutil.copyfile(REPO / "serve/hw/m3/runtime.h", GPU / "runtime.h")
shutil.copyfile(REPO / "serve/hw/m3/native-context.h", GPU / "native-context.h")
# Qualified generic bridge; current object/Step implementation and GPU Op.
core = GPU / "core"
(core / "freestanding").mkdir(parents=True, exist_ok=True)
# Compile the canonical Rust source. Identity is the sole generated source.
emit_native_core(model_manifest, model_header, boot_report["owner"]["vram_bytes"], GPU / "image.rs", captured_bytes=boot_report["captured_device_bytes"])
offload_payload, offload_objects, offload_provenance = prepare_offload(REPO, GPU / "offload", image_inputs.get("offload_source"))
if strata_data_report and Path(strata_data_report["source_catalog"]).resolve() != (Path(offload_provenance["source_catalog"]["directory"]) / "catalog.bin").resolve():
    raise ValueError("Fresh data must use the canonical offload source catalog")

(GPU / "image.c").write_text(
    '#include "'
    + str(REPO / "serve/offload/expert-probe.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/ple-probe.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/catalog.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/expert-input.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/ple-input.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/expert-set.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/source.c")
    + '"\n'
    + '#include "'
    + str(REPO / "serve/offload/data-input.c")
    + '\"\n'
    + '#include "'
    + str(REPO / "serve/offload/data-image.c")
    + '\"\n'
    + '#include "'
    + str(REPO / "serve/offload/program-image.c")
    + '\"\n'
    + '#include "'
    + str(GPU / "strata-data.h")
    + '\"\n'
    + '#include "'
    + str(GPU / "strata-graph-data.h")
    + '\"\n'
    + '#include "'
    + str(GPU / "strata-program-data.h")
    + '\"\n'
    + '#include "'
    + str(HERE / "image.c")
    + '"\n'
)
# The disk contains tokenizer, semantic weights/programs and bootstrap only.
reference = json.loads((paths["references"] / "text-reference.json").read_text())[0]
inputs = reference["input_ids"]
outputs = reference["output_ids"]
fixture = (
    struct.pack("<II", len(inputs), len(outputs))
    + struct.pack("<" + "I" * (len(inputs) + len(outputs)), *(inputs + outputs))
)
fixture_path = OUT / "fixture.bin"
if not (fixture_path.is_file() and fixture_path.stat().st_size == len(fixture)
        and fixture_path.read_bytes() == fixture):
    fixture_path.write_bytes(fixture)
segments = [
    (1, 0x300000000, Path(model["tokenizer"]) if model.get("tokenizer") else paths["models"] / "qwen3-0.6b/hf/tokenizer.json"),
    (2, 0x310000000, OUT / "fixture.bin"),
    (4, bringup["parameters"]["plan_base"], boot_plan),
    (5, 0x600000000, offload_payload),
    (6, 0x380000000, model_dir / model_manifest["payload"]["file"]),
]
if captured_payload:
    segments.insert(2,(3, 0x100000000, captured_payload))
if strata_program_payload:
    segments.append((7, 0, strata_program_payload))
if strata_data_payload:
    segments.append((8, 0, strata_data_payload))
arenas = [
    # Two isolated text instances, each512MiB linear +4MiB table capacity.
    # Keep them disjoint from captured SYS arenas and all disk segments.
    (0x500000000, 1 << 30, 1),
    (0x540000000, 8 << 20, 2),
    (0x40000000, 512 << 20, 4),
    (0x400000000, 2 << 30, 4),
]
native_segment=next(row for row in segments if row[0]==6)
native_bytes=native_segment[2].stat().st_size
occupied=[(start,start+count) for start,count,_ in arenas]
occupied += [(start,start+path.stat().st_size) for kind,start,path in segments if kind!=6 and start]
start=native_segment[1]
if model_disk:
    start=0
    segments=[(kind,0 if kind==6 else address,path) for kind,address,path in segments]
elif any(start<end and begin<start+native_bytes for begin,end in occupied):
    start=(max(end for _,end in occupied)+(2<<20)-1)&~((2<<20)-1)
    segments=[(kind,start if kind==6 else address,path) for kind,address,path in segments]
# Initial weights upload directly from the immutable Image into VRAM.
# Cover every fixed physical input/arena plus the working RAM allowance;
# parked Instances subsequently admit backing from the actual free RAM pool.
physical_end=max(0 if model_disk else start+native_bytes,*(end for _,end in occupied))
required_memory_mib=max(32768,((physical_end+(4<<30)+(1<<30)-1)//(1<<30))*1024)
image = prepare_disk(
    OUT, paths["images"], segments, arenas, a.code_only, external_native=model_disk
)
shutil.copyfile(REPO / "kernel/modelos.config", OUT / ".config")
run(
    [
        SRC / "scripts/config",
        "--file",
        OUT / ".config",
        "--enable",
        "MODELOS_ROLE_BOOT",
        "--enable",
        "ACPI",
        "--enable",
        "EFI",
        "--enable",
        "EFI_STUB",
        "--disable",
        "RANDOMIZE_BASE",
        "--disable",
        "RANDOMIZE_MEMORY",
    ]
)
# Compile the actual checked-out text sources and bind their paths to the
# receipt. The old external http-components.json object is historical only.
nic_firmware = prepare_nic_firmware(DATA / "rtl8126-firmware-data.h")
text_object, text_provenance = prepare_text(REPO, OUT / "text-component")
shutil.copyfile(text_object, DATA / "text-aot.o")
run(["bash", REPO / "kernel/role/build-runtime.sh", OUT / "role-runtime"])
if training_state is not None:
    run(["clang-19", "-c", GPU / "training-state.S", "-o", GPU / "training-state.o"])
    run(["ld.lld", "-r", OUT / "role-runtime/role-runtime.o", GPU / "training-state.o",
         "-o", DATA / "role-runtime.o"])
else:
    shutil.copyfile(OUT / "role-runtime/role-runtime.o", DATA / "role-runtime.o")
run(["bash", REPO / "serve/net/build.sh", OUT / "net-runtime"])
shutil.copyfile(OUT / "net-runtime/net-stack.o", DATA / "net-stack.o")
env = dict(
    os.environ,
    MODELOS_IMAGE_RS=str(GPU / "image.rs"),
    CARGO_TARGET_DIR=str(OUT / "core-target"),
    RUSTC_BOOTSTRAP="1",
    RUSTFLAGS="-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes",
)
run(
    [
        "cargo",
        "build",
        "--release",
        "--target=x86_64-unknown-none",
        "-Zbuild-std=core",
        "--manifest-path",
        REPO / "serve/core/freestanding/Cargo.toml",
    ],
    env=env,
)
roots = "mos_init mos_admit mos_admit_batch mos_admission_capacity mos_advance mos_submit mos_poll mos_in_flight mos_step_budget mos_ready_work mos_cancel mos_ack mos_stats mos_stop mos_quiesce mos_reload mos_management mos_park mos_activate mos_placement_poll mos_prefix_configure mos_prefix_layout mos_prefix_flush mos_prefix_stats".split()
roots += ['mos_strata_window_start', 'mos_strata_window_poll', 'mos_strata_window_retire']
roots += ['mos_strata_graph_start', 'mos_strata_graph_poll', 'mos_strata_graph_retire']
roots += ['mos_strata_graph_qmds', 'mos_strata_graph_push']
# Final C dispatch references these production token/commit staging ports.
roots += ['mos_strata_tokens_stage', 'mos_strata_rows_stage', 'mos_strata_commit_stage', 'mos_mtp_stage', 'mos_mtp_prompt_stage']
# Preserve the public per-Instance ABI through the partial Rust archive link.
roots += ['mos_request_memory_headroom', 'mos_instance_adopt', 'mos_instance_profile', 'mos_instance_policy', 'mos_instance_policy_get', 'mos_instance_policy_name', 'mos_instance_policy_knob', 'mos_instance_layer_routes', 'mos_instance_channel', 'mos_instance_gather_ns', 'mos_instance_gather_ready', 'mos_instance_text', 'mos_admit_batch_for', 'mos_admission_capacity_for', 'mos_ready_work_for', 'mos_step_budget_for']
roots += ['mos_ack_for', 'mos_activate_for', 'mos_admit_for', 'mos_advance_for', 'mos_cancel_for', 'mos_in_flight_for', 'mos_instance_create', 'mos_instance_default', 'mos_instance_destroy', 'mos_instance_next', 'mos_park_for', 'mos_placement_poll_for', 'mos_poll_for', 'mos_quiesce_for', 'mos_reload_for', 'mos_stats_for', 'mos_stop_for', 'mos_submit_for']
run(
    [
        "ld.lld",
        "-r",
        "--gc-sections",
        *[v for n in roots for v in ["-u", n]],
        OUT / "core-target/x86_64-unknown-none/release/libmodelos_kernel_core.a",
        *offload_objects,
        "-u",
        "mos_dispatch_publish_placement",
        "-u",
        "mos_strata_dispatch_create",
        "-u",
        "mos_strata_dispatch_cpu",
        "-u",
        "mos_strata_dispatch_destroy",
        "-u",
        "mos_strata_dispatch_phase_rows",
        "-u",
        "mos_strata_dispatch_marks",
        "-u",
        "mos_strata_ple_rows",
        "-u",
        "mos_strata_ple_decode_iq4",
        "-u",
        "mos_strata_expert_iq",   # the prompt path's CPU share calls the production Expert kernel directly
        "-o",
        DATA / "core-runtime.o",
    ]
)
run(["make", "-C", SRC, "O=" + str(OUT), "LLVM=1", "olddefconfig"])
assert "CONFIG_MODELOS_ROLE_BOOT=y\n" in (OUT / ".config").read_text(), (
    "Kconfig rejected the role entry; refusing a conventional Linux image"
)
run(
    [
        "make",
        "-C",
        SRC,
        "O=" + str(OUT),
        "LLVM=1",
        "MODELOS_TEXT_SOURCE=" + str(REPO / "serve/cpu-text"),
        "MODELOS_CORE_SOURCE=" + str(REPO / "serve/core"),
        "MODELOS_NET_SOURCE=" + str(REPO / "serve/net"),
        "MODELOS_ROLE_GPU_SOURCE=" + str(HERE),
        "KCFLAGS=-I" + str(REPO / "serve/offload") + " -I" + str(GPU / "offload"),
        "-j4",
        "bzImage",
    ]
)
build_client(OUT / "client")
restore_role_source()
atexit.unregister(restore_role_source)
oracle = paths["references"] / "text-reference.json"
# The prepared reference predates the complete provenance schema. Preserve its
# known origin and disclose missing worker/configuration pins, rather than
# inventing them. The framework must label this image diagnostic.
oracle_provenance = dict(
    engine="SGLang",
    version="0.5.23",
    model="Qwen3-0.6B",
    dtype="BF16",
    reference=str(oracle),
    worker_commit=None,
    missing=["worker_commit", "configuration"],
    boundary="prepared independent original-worker text and token oracle",
    diagnostic=True,
)

identity = source_identity(REPO)
final_state = current_build_state()
reuse_state = initial_state if final_state == initial_state else None
image_cleanup = retire_superseded(OUT, output_locked=True)
receipt = OUT / "build-done.json.next"
receipt.write_text(
    json.dumps(
        dict(
            pass_=True,
            reuse_state=reuse_state,
            reuse_outputs=[metadata(path) for path in (OUT/"arch/x86/boot/bzImage", image,
                OUT/"client/loadgen", OUT/"client/libmodelos_gate.so")],
            kernel=str(OUT / "arch/x86/boot/bzImage"),
            disk=str(image),
            required_memory_mib=required_memory_mib,
            catalog=model_manifest.get("catalog"),
            image_cleanup=image_cleanup,
            oracle=str(oracle),
            oracle_provenance=oracle_provenance,
            loadgen=str(OUT / "client/loadgen"),
            gate_library=str(OUT / "client/libmodelos_gate.so"),
            repo=identity["commit"],
            memory_admission=dict(memory_admission.record, measurement=memory_peak.finish()),
            source_identity=identity,
            text_component=text_provenance,
            offload_component=offload_provenance,
            placement_component=boot_report,
            image_inputs=str(a.inputs.resolve()),
            strata_programs=strata_program_report,
            strata_data=strata_data_report,
            strata_graphs=strata_graph_report,
            bringup_component=boot_report.get("named_program"),
            captured=captured,
            gpu_paths=["native"] if native_boot_selected else ["captured", "native"],
            native_gpu=False,
            source_native=False,
            gpu_relocation=True,
            gpu_placement_steps=True,
            gpu_placement_progress=True,
            native_model=model,
            model_disk=model_disk,
            training_state=training_state,
            nic_firmware=nic_firmware,
            role_source_patch=str(role_patch),
            linux=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip(),
        ),
        indent=2,
    )
    + "\n"
)
receipt.replace(OUT / "build-done.json")
# Publish: switch the stable name to this directory in one rename, so a reader sees either the old build or
# this one, never a half-written tree. Anything running from the old directory keeps its files: nothing is
# deleted here (image_cleanup retires superseded *images*, not build directories).
if OUT != LINK:
    if LINK.is_symlink() or not LINK.exists():
        pending = LINK.with_name(LINK.name + ".link-" + str(os.getpid()))
        pending.unlink(missing_ok=True)
        pending.symlink_to(OUT)
        pending.replace(LINK)
    else:
        # The stable name is still a real directory (a build from before this change, or an in-place one):
        # leave it alone rather than remove a directory a job may be reading.
        print(json.dumps(dict(build_link_skipped="stable name is a directory", built=str(OUT))), flush=True)
