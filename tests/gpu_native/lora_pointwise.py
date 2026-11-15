"""Native LoRA scale/add with the actual preceding WMMA delta as an operand."""

import json
from pathlib import Path
import shutil
from kernels.capture.training import backward
from tests.gpu_native import optimizer as optimizer_native

ELEMENTS = 131072


def prepare(base, compiled, output):
    from eval.result import source_identity

    base, compiled, output = map(Path, (base, compiled, output))
    source = json.loads((compiled / "lora-pointwise.json").read_text())
    done = json.loads((compiled / "done.json").read_text())
    if (
        done["cases"] != 56
        or len(source["cases"]) != 56
        or source["format"] != "modelos-lora-pointwise-v1"
        or source["tolerance"] != backward.TOLERANCE
    ):
        raise ValueError("Require accepted stock LoRA scale/add")
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in ("training_backward", "training_optimizer", "training_lora_forward")
    )
    kernel = source["kernel"]
    shutil.copyfile(compiled / kernel["cubin"], output / kernel["cubin"])
    cases = []
    for row in source["cases"]:
        i = row["index"]
        c = dict(
            row,
            **kernel,
            slot=first + i,
            stage="lora",
            native_kind=9,
            prior_slot=row["prior_matrix_slot"],
            prior_tag="lora-forward",
            prior_prefix=ELEMENTS * 2,
            prior_bytes=row["valid_elements"] * 2,
            shape=[1, ELEMENTS],
            valid_columns=row["valid_elements"],
            role="scale_add",
        )
        buffers = {}
        for name in ("input", "reference"):
            file = f"lora-pointwise-{i}-{name}.bin"
            shutil.copyfile(compiled / file, output / file)
            buffers[name] = dict(
                file=file,
                bytes=(output / file).stat().st_size,
                kind="input" if name == "input" else "reference",
            )
        file = f"lora-pointwise-{i}-output.bin"
        (output / file).write_bytes(b"\xa5" * (ELEMENTS * 2 + 256))
        buffers["output"] = dict(file=file, bytes=ELEMENTS * 2 + 256, kind="output")
        c.update(
            buffers=buffers,
            output_payload=dict(offset=128, bytes=ELEMENTS * 2, guard=128, guard_byte=165),
        )
        cases.append(c)
    manifest["training_lora_pointwise"] = dict(
        format="modelos-native-lora-pointwise-v1",
        cases=cases,
        tolerance=backward.TOLERANCE,
        producer_commit=source_identity()["commit"],
        source_base_bundle=str(base.resolve()),
        compiled_source=str(compiled.resolve()),
        compiled_producer_commit=source["producer_commit"],
        reference_producer_commit=source["reference_producer_commit"],
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)


def validate(root, manifest):
    """Use actual module argument widths and bounded fixture operands."""
    cases=manifest.get("training_lora_pointwise",{}).get("cases",[])
    for case in cases:
        actual=optimizer_native.parameter_sizes(Path(root)/case["cubin"],case["entry"])
        if actual!=[parameter["bytes"] for parameter in case["parameters"]]:
            raise ValueError("Pointwise argument widths differ from their module")
        for item in case["buffers"].values():
            path=Path(root)/item["file"]
            if Path(item["file"]).name!=item["file"] or path.is_symlink() or path.stat().st_size<item["bytes"]:
                raise ValueError("Pointwise operand exceeds its fixture file")
    return cases


def cuda(root, manifest, api, fixtures):
    return optimizer_native.cuda(
        root,
        manifest,
        api,
        fixtures,
        cases=validate(root, manifest),
        tag_prefix="lora-pointwise",
        compare_reference=backward.metrics,
    )


def emit_header(root, manifest, lines):
    return optimizer_native.emit_header(root, manifest, lines, cases=validate(root, manifest))


def compare(root, manifest, oracle, directory):
    result = backward.compare(
        root,
        manifest,
        oracle,
        directory,
        cases=validate(root, manifest),
        retirement="M7_LORA_POINTWISE_RETIRED",
        kind=0,
    )
    result["boundary"] = (
        "native LoRA scale/add with actual native delta; base projection retained from stock; not integrated training"
    )
    if manifest.get("training_lora_base"):
        result["boundary"] = (
            "native LoRA base+delta projections and scale/add on retained x; not integrated transformer training"
        )
    return result
