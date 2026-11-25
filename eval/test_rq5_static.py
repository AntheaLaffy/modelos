"""Light checks of eval/rq5_static.py: the line counter and the symbol grouping."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rq5_static as r  # noqa: E402


class LinesTest(unittest.TestCase):
    def test_rust_comments_strings_and_test_items(self):
        src = (
            "// comment\n"
            "fn a() {\n"
            "    let s = \"{ // inside a string\";\n"
            "    /* block\n"
            "       comment */ let x = 1;\n"
            "}\n"
            "\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    fn t() { assert!(true); }\n"
            "}\n"
            "fn b<'a>(x: &'a str) -> char { '}' }\n"
        )
        code, tests = r.rust_code_lines(src)
        self.assertEqual([i for i, v in enumerate(code) if v], [2, 3, 5, 6, 8, 9, 10, 11, 12])
        self.assertEqual(sorted(tests), [8, 9, 10, 11])


class OwnerTest(unittest.TestCase):
    def test_groups(self):
        cases = {
            "<modelos_core::gpu::channel::Channel as core::ops::drop::Drop>::drop": ("os::gpu", "os::gpu::channel"),
            "core::ptr::drop_in_place::<modelos_models[1a2b]::flash::Flash>": ("models::flash", "models::flash"),
            "<tokenizers::models::ModelWrapper as serde_core::de::Deserialize>::deserialize": ("third-party-crates", "tokenizers"),
            "compiler_builtins::mem::memcpy": ("rust-core-alloc-std", "compiler_builtins"),
        }
        for demangled, want in cases.items():
            self.assertEqual(r.owner("_RNv", demangled), want, demangled)
        self.assertEqual(r.owner("_ZN6strata3cpu3fooEi", "strata::cpu::foo(int)"), ("cpu-kernels-c++", "strata::cpu::foo"))
        self.assertEqual(r.owner("_ZN1a1fIiEEvT_", "void strata::kernels::cpu::f<int>(int)"),
                         ("cpu-kernels-c++", "strata::kernels::cpu"))
        self.assertEqual(r.owner("memcpy", "memcpy"), ("c-asm", "unattributed"))
        self.assertEqual(r.path_group("/workspaces/repository/os/engine/cpu/support.rs:38"), ("os::engine", "os::engine"))
        self.assertEqual(r.path_group("/x/rustlib/src/rust/library/compiler-builtins/src/mem.rs:1")[0], "rust-core-alloc-std")


if __name__ == "__main__":
    unittest.main()
