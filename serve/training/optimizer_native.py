"""AdamW diagnostic components through the existing native fixture interface."""

import json
import math
from pathlib import Path
import re
import shutil
import struct

TOLERANCE = dict(absolute=1e-8, relative=0.01)


def parameter_layout(path, entry):
    """Read CUDA KPARAM_INFO offsets/widths and the full parameter extent."""
    data = Path(path).read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Require little-endian ELF64")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * stride) for i in range(count)]
    strings = data[sections[names][4] : sections[names][4] + sections[names][5]]
    target = ".nv.info." + entry
    for row in sections:
        name = strings[row[0] :].split(b"\x00", 1)[0].decode()
        if name != target:
            continue
        info = data[row[4] : row[4] + row[5]]
        at = 0
        parameters = {}
        parameter_bytes = 0
        while at < len(info):
            kind, attribute, value = struct.unpack_from("<BBH", info, at)
            at += 4
            size = value if kind == 4 else 0
            body = info[at : at + size]
            at += size
            if attribute == 0x17:
                ordinal = struct.unpack_from("<H", body, 4)[0]
                parameters[ordinal] = dict(offset=struct.unpack_from("<H", body, 6)[0],
                    bytes=struct.unpack_from("<I", body, 8)[0] >> 18)
            elif attribute == 0x19:
                parameter_bytes = value
            elif attribute == 0x0a:
                parameter_bytes = struct.unpack_from("<H", body, 6)[0]
        return dict(parameters=[parameters[i] for i in range(len(parameters))], bytes=parameter_bytes)
    raise ValueError("Missing optimizer parameter metadata")


def parameter_sizes(path, entry):
    return [parameter["bytes"] for parameter in parameter_layout(path, entry)["parameters"]]


def prepare(base, compiled, output):
    base, compiled, output = map(Path, (base, compiled, output))
    source = json.loads((compiled / "optimizer.json").read_text())
    done = json.loads((compiled / "done.json").read_text())
    if (
        source["format"] != "modelos-adamw-compiled-v2"
        or source["tolerance"] != TOLERANCE
    ):
        raise ValueError("Require qualified two-kernel AdamW inputs")
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = 5 + len(manifest.get("training_backward", {}).get("cases", []))
    cases = []
    for stage, kernel in source["kernels"].items():
        shutil.copyfile(compiled / kernel["cubin"], output / kernel["cubin"])
        actual = parameter_sizes(output / kernel["cubin"], kernel["entry"])
        widths = [p["bytes"] for p in kernel["parameters"]]
        if actual == widths + [8, 8]:
            # Triton's pointwise launcher appends global/profile scratch.
            # These kernels require no scratch; CUDA/native gates verify ABI.
            kernel["parameters"] += [dict(u64=0, bytes=8), dict(u64=0, bytes=8)]
        elif actual != widths:
            raise ValueError("Changed optimizer cubin ABI")
    for row in source["cases"]:
        i = row["index"]
        stage = row["stage"]
        kernel = source["kernels"][stage]
        case = dict(
            row,
            **kernel,
            slot=first + i,
            prior_slot=first + i - 1 if stage == "update" else 0,
            shape=[1, kernel["output_bytes"] // 2],
        )
        buffers = {}
        for name in ("input", "reference"):
            file = f"optimizer-{i}-{name}.bin"
            shutil.copyfile(compiled / file, output / file)
            buffers[name] = dict(
                file=file,
                bytes=(output / file).stat().st_size,
                kind="input" if name == "input" else "reference",
            )
        file = f"optimizer-{i}-output.bin"
        size = kernel["output_bytes"]
        (output / file).write_bytes(b"\xa5" * (size + 256))
        buffers["output"] = dict(file=file, bytes=size + 256, kind="output")
        case.update(
            buffers=buffers, output_payload=dict(offset=128, bytes=size, guard=128, guard_byte=165)
        )
        cases.append(case)
    manifest["training_optimizer"] = dict(
        format="modelos-native-adamw-v1",
        cases=cases,
        tolerance=TOLERANCE,
        producer_commit=source["producer_commit"],
        compiled_source=str(compiled),
        reference_producer_commit=source["reference_producer_commit"],
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)


def validate(root, manifest):
    training = manifest.get("training_optimizer")
    if training is None:
        return []
    cases = training["cases"]
    first = 5 + len(manifest.get("training_backward", {}).get("cases", []))
    if (
        training["format"] != "modelos-native-adamw-v1"
        or training["tolerance"] != TOLERANCE
        or len(cases) != 280
    ):
        raise ValueError("Changed AdamW component identity")
    coverage = {}
    for i, c in enumerate(cases):
        stage = "moments" if i % 2 == 0 else "update"
        size = 49152 if stage == "moments" else 16384
        if (
            c["index"] != i
            or c["slot"] != first + i
            or c["stage"] != stage
            or c["elements"] != 8192
            or c["prior_slot"] != (first + i - 1 if i % 2 else 0)
            or c["prior_prefix"] != (16384 if i % 2 else 0)
            or c["grid"] != [64, 1, 1]
            or c["block"] != [128, 1, 1]
            or c["dynamic_shared"] != 0
            or c["cubin"] != f"optimizer-{stage}.cubin"
            or c["output_bytes"] != size
            or c["output_payload"] != dict(offset=128, bytes=size, guard=128, guard_byte=165)
        ):
            raise ValueError("Changed AdamW extent/launch/causal connection")
        if [p["bytes"] for p in c["parameters"]] != parameter_sizes(
            Path(root) / c["cubin"], c["entry"]
        ):
            raise ValueError("Optimizer argument widths differ from cubin")
        key = (c["adapter"], c["parameter"], c["offset"])
        coverage.setdefault(key, []).append(stage)
        if i % 2 and key != (
            cases[i - 1]["adapter"],
            cases[i - 1]["parameter"],
            cases[i - 1]["offset"],
        ):
            raise ValueError("Foreign AdamW intermediate")
        for name, bytes_ in dict(input=65536, reference=size, output=size + 256).items():
            item = c["buffers"][name]
            path = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or path.is_symlink()
                or item["bytes"] != bytes_
                or path.stat().st_size != bytes_
            ):
                raise ValueError("Changed AdamW buffer extent")
        for p in c["parameters"]:
            if "buffer" in p:
                limit = 65536 if p["buffer"] == "input" else size + 128
                if (
                    p["buffer"] not in ("input", "output")
                    or p["bytes"] != 8
                    or not 0 <= p.get("add", 0) < limit
                ):
                    raise ValueError("Changed AdamW semantic pointer")
            elif p not in (dict(i32=8192, bytes=4), dict(u64=0, bytes=8)):
                raise ValueError("Changed AdamW scalar")
    expected = {
        (f"model.layers.{layer}.self_attn.{t}_proj", p, o)
        for layer in range(28)
        for t in ("q", "v")
        for p in ("a", "b")
        for o in ([0, 8192] if t == "q" and p == "b" else [0])
    }
    if set(coverage) != expected or any(v != ["moments", "update"] for v in coverage.values()):
        raise ValueError("Incomplete AdamW parameter coverage")
    return cases


def metrics(actual, reference):
    lengths_match = len(actual) == len(reference) and bool(actual)
    maximum = 0.0
    failures = 0
    for a, b in zip(struct.iter_unpack("<H", actual), struct.iter_unpack("<H", reference)):
        x = struct.unpack("<f", struct.pack("<I", a[0] << 16))[0]
        y = struct.unpack("<f", struct.pack("<I", b[0] << 16))[0]
        difference = abs(x - y)
        maximum = max(maximum, difference)
        failures += not (
            math.isfinite(x)
            and math.isfinite(y)
            and difference <= 1e-8 + 0.01 * abs(y)
            and (y != 0 or x == 0)
        )
    elements = min(len(actual), len(reference)) // 2
    return dict(pass_=True, numerical_match=failures == 0 and lengths_match,
        lengths_match=lengths_match, failures=failures, elements=elements,
        mismatch_rate=failures / elements if elements else None,
        max_absolute=maximum, tolerance=TOLERANCE)


def cuda(
    root,
    manifest,
    api,
    fixtures,
    *,
    cases=None,
    tag_prefix="optimizer",
    compare_reference=None,
    inplace_buffer=None,
):
    results = {}
    for c in validate(root, manifest) if cases is None else cases:
        slot = c["slot"]
        tag = f"{tag_prefix}-{slot}"
        for second in (False, True):
            key = "second_prior_" if second else "prior_"
            prior_slot = c.get(key + "slot", 0)
            if not prior_slot:
                continue
            path = Path(root) / c["buffers"]["input"]["file"]
            prefix = c[key + "prefix"]
            original = path.read_bytes()
            prior = (
                Path(root) / f"cuda-{c.get(key + 'tag', tag_prefix)}-{prior_slot}-output.bin"
            ).read_bytes()
            count = c.get(key + "bytes", len(prior))
            if count > len(prior) or prefix + count > len(original):
                raise ValueError("Invalid causal input slice")
            path.write_bytes(original[:prefix] + prior[:count] + original[prefix + count :])

        def parameters(pointers):
            return [
                struct.pack("<Q", pointers[p["buffer"]] + p.get("add", 0))
                if "buffer" in p
                else struct.pack("<i", p["i32"])
                if "i32" in p
                else struct.pack("<Q", p["u64"])
                for p in c["parameters"]
            ]

        result = fixtures.cuda_component(
            root,
            c,
            api,
            parameters,
            tag,
            compare_reference=lambda actual, expected: compare_reference(actual, expected, c)
            if compare_reference
            else metrics(actual, expected),
            inplace_buffer=inplace_buffer,
        )
        results[str(slot)] = dict(result, output=str(Path(root) / f"cuda-{tag}-output.bin"))
    return dict(pass_=True, count=len(results), cases=results)


def emit_header(root, manifest, lines, *, cases=None):
    cases = validate(root, manifest) if cases is None else cases
    if not cases:
        return []

    def blob(symbol, file):
        path = (Path(root) / file).resolve()
        n = path.stat().st_size
        asm = f".pushsection .rodata\n.balign 8\n.global {symbol}\n{symbol}:\n.incbin {json.dumps(str(path))}\n.popsection\n"
        lines.extend([f"extern const u8 {symbol}[{n}];", "__asm__(" + json.dumps(asm) + ");"])

    for stage, cubin in dict((c["stage"], c["cubin"]) for c in cases).items():
        blob("m7_optimizer_" + stage, cubin)
    for c in cases:
        slot = c["slot"]
        sym = f"m7_optimizer_input_{slot}"
        blob(sym, c["buffers"]["input"]["file"])
        lines.append(
            f"static const struct native_input m7_optimizer_inputs_{slot}[]={{{{{sym},{c['buffers']['input']['bytes']}}}}};"
        )
        args = []
        for p in c["parameters"]:
            args.append(
                "{" + f"{0 if p['buffer'] == 'input' else 1},{p.get('add', 0)},0,8" + "}"
                if "buffer" in p
                else "{-1,0," + str(p["i32"]) + ",4}"
                if "i32" in p
                else "{-1,0,0,8}"
            )
        lines.append(
            f"static const struct native_argument m7_optimizer_args_{slot}[]={{"
            + ",".join(args)
            + "};"
        )
    return cases


def case_lines(root, cases):
    for c in cases:
        slot = c["slot"]
        sym = "m7_optimizer_" + c["stage"]
        yield (
            "{"
            + f"{sym},sizeof({sym}),"
            + json.dumps(c["entry"])
            + ","
            + json.dumps(str(Path(root) / c["cubin"]))
            + ",{"
            + ",".join(map(str, c["grid"]))
            + "},{"
            + ",".join(map(str, c["block"]))
            + "},"
            + str(c["dynamic_shared"])
            + ","
            + f"m7_optimizer_inputs_{slot},1,m7_optimizer_args_{slot},{len(c['parameters'])},128,{c['output_bytes']},{c.get('native_kind', 6)},NULL,{slot},{c['prior_slot']},{c['prior_prefix']},{c.get('prior_bytes', 0)},{c.get('second_prior_slot', 0)},{c.get('second_prior_prefix', 0)},{c.get('second_prior_bytes', 0)}"
            + "},"
        )


def compare(root, manifest, oracle, directory):
    cases = validate(root, manifest)
    directory = Path(directory)
    oracle_complete = bool(oracle.get("pass_") and oracle.get("count") == len(cases))
    log = (directory / "eval-boot.log").read_text(errors="replace")
    retired = re.findall(
        r"M7_OPTIMIZER_RETIRED slot=(\d+) kind=0 release=79 compute_fenced=1 mmu_fenced=1", log
    )
    retirement_observed = len(retired) == len(cases) and {int(x) for x in retired} == {c["slot"] for c in cases}
    results = []
    for c in cases:
        raw = (directory / f"native-output-{c['slot']}.bin").read_bytes()
        guard_match = (len(raw) == c["output_bytes"] + 256
            and raw[:128] == b"\xa5" * 128 and raw[-128:] == b"\xa5" * 128)
        actual = raw[128:-128]
        exact_native_cuda = actual == Path(oracle["cases"][str(c["slot"])]["output"]).read_bytes()
        results.append(
            dict(
                slot=c["slot"],
                stage=c["stage"],
                exact_native_cuda=exact_native_cuda, guard_match=guard_match,
                **metrics(actual, (Path(root) / c["buffers"]["reference"]["file"]).read_bytes()),
            )
        )
    return dict(
        pass_=True,
        count=len(results),
        cases=results,
        oracle_complete=oracle_complete, retirement_observed=retirement_observed,
        boundary="native AdamW component differences reported; not full training",
    )
