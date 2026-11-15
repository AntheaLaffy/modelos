"""Named program encoding, input derivation and undecoded-field boundaries."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from kernels.capture import program


class BringupProgram(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.driver = self.root / "driver"
        path = self.driver / program.RPC_SOURCE
        path.parent.mkdir(parents=True)
        path.write_text("X(GSP, GSP_RM_ALLOC, 103)\n")
        register = self.driver / "src/common/inc/swref/published/blackwell/gb100/dev_gsp.h"
        register.parent.mkdir(parents=True)
        register.write_text("#define NV_PGSP_MAILBOX 0x110040 /* RW-4R */\n")
        self.capture = self.root / "captured.bin"
        owner = struct.pack("<8Q", 1, 0x20000000, 4096, 0x4000000000, 4096, 1, 2, 3)
        self.capture.write_bytes(
            program.OP.pack(17, 0, 0x110040, 0)
            + program.OP.pack(3, 16, program.DEFAULTS["sys_high"], 0)
            + bytes(16)
            + program.OP.pack(13, 4, program.DEFAULTS["sys_high"] + 16, 0)
            + b"ABCD"
            + program.OP.pack(18, 4, program.DEFAULTS["bar2"] + 0x90, 0)
            + b"EFGH"
            + program.OP.pack(29, len(owner), 0, 0)
            + owner
            + program.OP.pack(0, 0, 0, 0)
        )
        self.bundle = self.root / "named"
        program.import_capture(self.capture, self.bundle, self.driver)
        self.output = self.root / "generated.bin"

    def test_complete_byte_equality_and_unexplained_count_without_capture(self):
        expected = self.capture.read_bytes()
        self.capture.unlink()
        report = program.emit(self.bundle, self.output)
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(report["bytes"], len(expected))
        self.assertEqual((report["operations"], report["unexplained"]), (6, 1))

    def test_bar_address_is_an_expression_and_hardware_inputs_reach_header(self):
        header = self.root / "hardware.h"
        new_bar = program.DEFAULTS["bar2"] + (1 << 30)
        report = program.emit(
            self.bundle,
            self.output,
            dict(bar2=new_bar, gpu_id=0x1234, vram_bytes=16 << 30, plan_base=0x240000000),
            header,
        )
        self.assertEqual(list(program.operations(self.output))[3][1], new_bar + 0x90)
        self.assertIn("#define M3_GPU_DEVICE_ID 4660U", header.read_text())
        self.assertIn("#define M3_VRAM_BYTES 17179869184ULL", header.read_text())

    def test_opaque_pointer_and_firmware_changes_are_explicit_errors(self):
        for parameters in [dict(sys_high=0x500000000), dict(firmware="other"), dict(vram_bytes=1)]:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                program.emit(self.bundle, self.output, parameters)

    def test_rpc_header_is_generated_by_named_function(self):
        rpc = struct.pack("<8I", 1, 0x43505256, 36, 103, 0, 0, 7, 0) + b"body"
        self.capture.write_bytes(program.OP.pack(5, len(rpc), 0x25, 0) + rpc)
        bundle = self.root / "rpc-program"
        manifest = program.import_capture(self.capture, bundle, self.driver)
        program.emit(bundle, self.output)
        self.assertEqual(self.output.read_bytes(), self.capture.read_bytes())
        key = next(iter(manifest["catalog"]))
        self.assertIn("GSP_RM_ALLOC", key)
        manifest["catalog"][key]["function"] = 104
        (bundle / "program.json").write_text(json.dumps(manifest))
        report = program.emit(bundle, self.output)
        data = next(program.operations(self.output))[3]
        self.assertEqual(struct.unpack_from("<I", data, 12)[0], 104)

    def test_rpc_class_names_do_not_confuse_method_offsets_with_class_ids(self):
        header = self.driver / "src/common/sdk/nvidia/inc/class/clcec0.h"
        header.parent.mkdir(parents=True)
        header.write_text(
            "#define UNRELATED_SET_OBJECT 0x0\n#define BLACKWELL_COMPUTE_B 0xCEC0\n"
        )
        for value in (0, 0xCEC0):
            rpc = struct.pack("<12I", 1, 0x43505256, 48, 103, 0, 0, 7, 0, 1, 2, 3, value)
            self.capture.write_bytes(program.OP.pack(5, len(rpc), 0x25, 0) + rpc)
            manifest = program.import_capture(
                self.capture, self.root / ("class-" + str(value)), self.driver
            )
            definition = next(iter(manifest["catalog"].values()))
            self.assertNotIn("UNRELATED_SET_OBJECT", definition["name"])
            self.assertEqual(definition["explained"], value == 0xCEC0)
            self.assertIn("UNEXPLAINED_0" if value == 0 else "BLACKWELL_COMPUTE_B",
                          definition["name"])

    def test_one_image_emits_named_boot_without_opening_recorded_plan(self):
        from serve.image.captured import prepare

        owner = [1, 0x20000000, 2 << 30, 0x4000000000, 34189869056, 1, 2, 3]
        rows = list(program.operations(self.capture))
        with self.capture.open("wb") as out:
            for kind, address, value, data in rows:
                if kind == 29:
                    data = struct.pack("<8Q", *owner)
                if kind == 0:
                    out.write(program.OP.pack(27, 0, 4096, 1))
                out.write(program.OP.pack(kind, len(data), address, value) + data)
        bundle = self.root / "dual-named"
        program.import_capture(self.capture, bundle, self.driver)
        expected = self.capture.read_bytes()
        self.capture.unlink()
        files = ["plan.bin", "memory.bin", "state-data.h", "family-data.h", "bringup-aliases.h"]
        for name in files[1:]:
            (self.root / name).write_bytes(b"retained serving input")
        (self.root / "input.json").write_text(json.dumps(dict(
            format="modelos-dual-path-input-v1", files=files,
            owner=owner, captured_device_bytes=0,
        )))
        config = dict(directory=str(self.root), program=dict(directory=str(bundle)))
        plan, payload, report = prepare(config, self.root / "build")
        self.assertEqual(plan.read_bytes(), expected)
        self.assertEqual(payload, self.root / "memory.bin")
        self.assertEqual(report["owner"]["channel"], 3)
        self.assertNotIn(str(self.root / "plan.bin"), report["files"])
        self.assertEqual(report["named_program"]["operations"], 7)
        metadata = json.loads((self.root / "input.json").read_text())
        metadata["owner"][-1] = 4
        (self.root / "input.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "ownership"):
            prepare(config, self.root / "build")
        self.assertFalse(plan.exists())

    def test_changed_payload_and_truncation_are_rejected(self):
        (self.bundle / "data.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed named program"):
            program.emit(self.bundle, self.output)
        self.capture.write_bytes(program.OP.pack(3, 4, 0, 0) + b"x")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(program.operations(self.capture))
        self.assertEqual(json.loads((self.bundle / "program.json").read_text())["version"], 2)


class PrivateRootDomain(unittest.TestCase):
    def test_scope_uses_successful_paired_private_constructor_and_selected_pdb(self):
        from kernels.capture import replay as compile_boot as boot
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / name for name in ("left", "right"))
            identity, root = (12, 34), (0x40000, 1)
            def request(fn, seq, fields, params, prefix=64):
                p = bytearray(prefix + len(params))
                struct.pack_into("<I", p, 12, fn)
                struct.pack_into("<I", p, 24, seq)
                struct.pack_into("<4I", p, 32, *fields)
                p[prefix:] = params
                return bytes(24) + p
            def reply(fn, seq, status=0):
                p = bytearray(64)
                struct.pack_into("<4I", p, 12, fn, status, 0, seq)
                return p
            vas = struct.pack("<IIQQQI4xQI4x", 0, 0, (1 << 47)-4096, 0, 0, 0, 4096, 0)
            params = bytearray(64)
            struct.pack_into("<IIQQQI", params, 0, 0, 0, 2 << 20, 4 << 30, (4 << 30)+(512 << 20)-1, 1)
            struct.pack_into("<QQIB", params, 40, root[0], 16, 1, 56)
            rows = [(0x25, 16, request(0x67, 1, (12, 2, 34, 0x90f1), vas)),
                    (0x25, 2, reply(0x67, 1)),
                    (0x25, 16, request(0x4c, 2, (12, 34, 0x90f10106, 0), params, 72)),
                    (0x25, 2, reply(0x4c, 2)), (0, 11, b"ready-to-submit")]
            def write(path, records):
                with path.open("wb") as f:
                    for i, (a, k, d) in enumerate(records, 1):
                        f.write(boot.H.pack(i, 0, a, k, len(d))); f.write(d)
            # GSP asynchronous/unrelated notifications may reuse sequence0.
            rows = [(0x25, 2, reply(0x1000, 0)), (0x25, 2, reply(0x1001, 0))] + rows
            write(left, rows); write(right, rows)
            expected = (1, 12, 34, *root, 4096, (1 << 47)-4096, 4 << 30, 512 << 20)
            self.assertEqual(boot.private_domain(left, right, identity, root), expected)
            # Compile the very same live decoder used after GSP receive().
            import ctypes, subprocess
            repo=Path(__file__).resolve().parents[1]
            c=Path(directory)/"live.c";lib=Path(directory)/"live.so"
            c.write_text('''#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8;
#include "serve/hw/m3/private-domain.h"
static struct m3_domain_trace trace;
void reset(void){memset(&trace,0,sizeof(trace));}
void request(const u8 *p,u32 n){m3_domain_request(&trace,p,n);}
void reply(const u8 *p,u32 n){m3_domain_reply(&trace,p,n);}
int finish(u64 root,u32 tier,u64 *out){return m3_domain_finish(&trace,root,tier,(void *)out);}
''')
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-shared","-fPIC","-I",str(repo),str(c),"-o",str(lib)],check=True)
            live=ctypes.CDLL(str(lib));live.request.argtypes=live.reply.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
            live.finish.argtypes=[ctypes.c_uint64,ctypes.c_uint32,ctypes.c_void_p]
            def feed(records):
                for _,k,d in records:
                    if k in (2,16):
                        b=bytes(d[24:] if k==16 else d)
                        (live.request if k==16 else live.reply)(b,len(b))
            result=(ctypes.c_uint64*9)()
            live.reset();feed(rows)
            self.assertEqual(live.finish(*root,result),1)
            self.assertEqual(tuple(result),expected)
            self.assertEqual(live.finish(root[0]+4096,1,result),0)
            live.reset();feed([r for r in rows if r[1]!=2])
            self.assertEqual(live.finish(*root,result),0)
            live.reset();feed(rows)
            live.reply(bytes(reply(0x67,1)),64) # duplicate acknowledgement quarantines
            self.assertEqual(live.finish(*root,result),0)

            with self.assertRaises(ValueError):
                boot.private_domain(left, right, identity, (root[0]+4096, 1))
            for row, offset in ((2, 24+64), (2, 24+68), (3, 16), (4, 24+72+40)):
                changed = [(a, k, bytearray(d)) for a, k, d in rows]
                changed[row][2][offset] ^= 1
                write(right, changed)
                with self.subTest(row=row, offset=offset), self.assertRaises(ValueError):
                    boot.private_domain(left, right, identity, root)
            write(right, rows)
            resize = rows[:-1]+[(0x25,16,request(0x4c,3,(12,2,0x80180e,0),bytes(16),72))]+rows[-1:]
            write(right, resize)
            with self.assertRaises(ValueError):
                boot.private_domain(left, right, identity, root)
