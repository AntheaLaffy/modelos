"""Boot RAM geometry and explicit memory configuration, without a guest."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from serve.image.boot_memory import required_memory_mib


class BootMemory(unittest.TestCase):
    def test_explicit_guest_size_keeps_the_existing_floor_and_no_disk_reservation(self):
        self.assertEqual(required_memory_mib(24<<30),32768)
        self.assertEqual(required_memory_mib(24<<30,45056),45056)
        self.assertEqual(required_memory_mib(24<<30,1024),32768)
        for invalid in [True,-1,'45056']:
            with self.assertRaises(ValueError):required_memory_mib(24<<30,invalid)

    def test_actual_allocator_cannot_park_large8b_in_the32g_boot_arena_geometry(self):
        # A deliberately generous physical upper bound includes even E820
        # holes and omits other live objects. Failure here proves that actual
        #32GiB RAM cannot supply one contiguous weight object either.
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);program=root/'check.rs'
            code='''#[path = "MEMORY"] mod memory;
use memory::{ObjectMemory,Kind,Tier,Range};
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
'''.replace('MEMORY',str(repo/'serve/core/src/memory.rs'))
            program.write_text(code)
            subprocess.run(['rustc','--edition=2021','-O',str(program),'-o',str(root/'check')],check=True,capture_output=True,text=True)
            result=subprocess.run([str(root/'check')],check=True,capture_output=True,text=True)
            print(result.stdout,end='')


if __name__=='__main__':unittest.main()
