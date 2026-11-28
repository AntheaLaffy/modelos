"""Boot RAM geometry and explicit memory configuration, without a guest."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from kernels.capture.image.boot_memory import required_memory_mib, q35_ram_top


class BootMemory(unittest.TestCase):
    def test_only_implicit_guest_size_keeps_the_existing_floor(self):
        self.assertEqual(required_memory_mib(24<<30),32768)
        self.assertEqual(required_memory_mib(24<<30,45056),45056)
        self.assertEqual(required_memory_mib(24<<30,24576),24576)
        for invalid in [True,0,-1,'45056']:
            with self.assertRaises(ValueError):required_memory_mib(24<<30,invalid)

    def test_explicit_size_fits_real_fixed_inputs_without_working_allowance(self):
        # Retained actual image.json: arenas end21GiB+8MiB; the fixture is
        # loaded at24GiB, while the native0.6/8B banks have physical0 on disk.
        occupied_end=max((21<<30)+(8<<20),(24<<30)+5644800)
        self.assertEqual(required_memory_mib(occupied_end,24576),24576)
        self.assertEqual(q35_ram_top(24576),26<<30)
        self.assertEqual(q35_ram_top(32768),34<<30)
        # Exact exclusive end fits. One more occupied byte must fail, never
        # grow the requested guest or add a fixed working margin.
        self.assertEqual(required_memory_mib(26<<30,24576),24576)
        with self.assertRaisesRegex(ValueError,r'role_memory_mib=24576.*physical_end=27917287425.*physical_end=27917287424'):
            required_memory_mib((26<<30)+1,24576)
        with self.assertRaisesRegex(ValueError,r'role_memory_mib=1024'):
            required_memory_mib(occupied_end,1024)

    def test_actual_allocator_cannot_park_large8b_in_the32g_boot_arena_geometry(self):
        # A deliberately generous physical upper bound includes even E820
        # holes and omits other live objects. Failure here proves that actual
        #32GiB RAM cannot supply one contiguous weight object either.
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);program=root/'check.rs'
            code='''use modelos_core::memory::{ObjectMemory,Kind,Tier,Range};
fn main(){
 let weights=16_393_437_184u64;
 for guest in [32u64,44] {
  let mut m=ObjectMemory::<32,32>::new(1);
  m.add_range(Tier::Ram,Range{address:1<<20,bytes:((guest+2)<<30)-(1<<20)}).unwrap();
  for(address,bytes)in[(0x500000000,1<<30),(0x540000000,8<<20),(0x40000000,512<<20),(0x400000000,2<<30)]{
   m.import(Kind::Program,Tier::Ram,Range{address,bytes}).unwrap();
  }
  let largest=m.largest_free_aligned(Tier::Ram,2<<20).unwrap();
  assert!(m.stats(Tier::Ram).free_bytes>weights);
  let object=m.allocate(Kind::Tensor,Tier::Ram,weights,2<<20);
  if guest==32 {assert!(largest<weights&&object.is_err());}
  else {assert!(largest>=weights);m.free(object.unwrap()).unwrap();}
  println!("BOOT_RAM_GEOMETRY guest_gib={} largest_upper_bound={} weights={} no_guest=1",guest,largest,weights);
 }
}
'''
            program.write_text(code)
            # memory is a module directory whose own files name `crate::resources`,
            # `crate::gpu` and `crate::model`, so a bare `#[path]` include of one
            # file no longer compiles. Link the crate Cargo already built, the
            # same rlib tests/flash_cpu_layer.py links, then run the same check.
            from tools.paths import paths
            debug=paths['build']/'cargo/debug'
            subprocess.run(['rustc','--edition=2021','-O',
                            '--extern','modelos_core='+str(debug/'libmodelos_core.rlib'),
                            '-Ldependency='+str(debug/'deps'),
                            str(program),'-o',str(root/'check')],check=True,capture_output=True,text=True)
            result=subprocess.run([str(root/'check')],check=True,capture_output=True,text=True)
            print(result.stdout,end='')

    def test_the_launcher_honours_an_explicit_size_and_keeps_the_legacy_default(self):
        # The build receipt resolves the RAM (and refuses a request that cannot hold the Image's occupied
        # boot physical ranges). The launcher must not raise it AGAIN: a fixed max(32768, role) gave a
        # 24 GiB request a 32 GiB guest, silently (DMA, 11-14). Unspecified still means the legacy 32 GiB.
        import tempfile
        from eval.guest import Guest
        with tempfile.TemporaryDirectory(dir='/workspaces/modelos/jobs') as directory:
            run = Path(directory)
            sized = lambda **kw: Guest(['qemu-system-x86_64'], run, **{'profile': 'small', **kw})
            self.assertEqual(sized().memory_mib, 32768)
            self.assertEqual(sized(role_memory_mib=24576).memory_mib, 24576)
            self.assertEqual(sized(role_memory_mib=45056).memory_mib, 45056)
            # cpu-only keeps its own floor semantics, cap included.
            self.assertEqual(sized(profile='cpu-only').memory_mib, 26624)
            self.assertEqual(sized(profile='cpu-only', role_memory_mib=45056).memory_mib, 45056)

    def test_the_launcher_passes_an_explicit_request_and_a_computed_requirement(self):
        # a lane Turn92: passing `requested` alone loses a computed requirement -- an embedded boot end
        # needing 44 GiB yields required 45056 with requested None, and the launcher would default to
        # 32 GiB. The one rule both callers use must keep each case.
        from eval.guest import requested_role_memory
        self.assertEqual(requested_role_memory({'requested_memory_mib': 24576,
                                                'required_memory_mib': 24576}), 24576)
        self.assertEqual(requested_role_memory({'requested_memory_mib': None,
                                                'required_memory_mib': 45056}), 45056)
        self.assertEqual(requested_role_memory({'requested_memory_mib': None,
                                                'required_memory_mib': 32768}), 32768)
        # Nothing resolved at all: the launcher's own default applies.
        self.assertIsNone(requested_role_memory({}))
        self.assertIsNone(requested_role_memory(None))

    def test_the_q35_two_gib_low_split_is_named_in_the_machine(self):
        # The Image's fixed physical inputs are placed against q35_ram_top's geometry, so the guest must
        # ask for that geometry rather than inherit whatever qemu's default happens to be.
        import inspect
        from eval import guest
        source = inspect.getsource(guest.Guest.start)
        self.assertIn('max-ram-below-4g=2G', source)


    def test_a_writable_disk_is_a_copy_the_guest_may_write(self):
        # Every plain input disk is exported `readonly=on`, which is right for a model and wrong for a
        # cache. A writable disk must therefore be a SEPARATE copy: a read-only mirror may hard-link the
        # source, and a guest writing through that link would write the input inode (DMA, kv).
        import os
        from eval import guest as guest_module
        from tools.paths import paths
        root = paths["workspace"] / ".writable-disk-test"
        root.mkdir(parents=True, exist_ok=True)
        try:
            source = root / "cache.raw"
            source.write_bytes(b"x" * 4096)
            built = guest_module.Guest(["true"], root / "run", "cpu-only", None, False, False,
                                       None, None, 2048, data_disks=[source], writable_disks=[source])
            self.assertNotEqual(str(built.data_disks[0]), str(built.writable_disks[0]))
            self.assertIn("/writable/", str(built.writable_disks[0]))
            self.assertNotEqual(os.stat(built.data_disks[0]).st_ino,
                                os.stat(built.writable_disks[0]).st_ino)
            built.writable_disks[0].write_bytes(b"y" * 4096)
            self.assertEqual(source.read_bytes()[:1], b"x", "writing the copy must not touch the input")
        finally:
            import shutil
            shutil.rmtree(root, ignore_errors=True)


if __name__=="__main__":unittest.main()
