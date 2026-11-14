#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual address-wait algorithm, instruction races, and a real host release."""
from pathlib import Path
import json,subprocess,tempfile
ROOT=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='modelos-wait-') as temporary:
 p=Path(temporary)
 subprocess.run(['rustc','--edition=2021','--test',str(ROOT/'wait.rs'),'-o',str(p/'unit')],check=True)
 subprocess.run([str(p/'unit'),'--test-threads=1'],check=True)
 # Include the production module directly. The publisher touches the same
 # coherent atomic word; this path executes real UMONITOR/UMWAIT when offered
 # by this CPU, rather than declaring the instruction doubles a hardware pass.
 harness='#[path = '+json.dumps(str(ROOT/'wait.rs'))+'] mod wait;\nuse wait::mos_role_wait_word;\n'+'''
fn main() {
 use std::sync::{Arc,atomic::{AtomicU32,Ordering}};
 let word=Arc::new(AtomicU32::new(!7));
 let publish=word.clone();
 let worker=std::thread::spawn(move || {
  std::thread::sleep(std::time::Duration::from_millis(2));
  publish.store(7,Ordering::Release);
 });
 let end=std::time::Instant::now()+std::time::Duration::from_secs(2);
 loop {
  let rc=unsafe{mos_role_wait_word(word.as_ptr(),7,4096)};
  assert!(rc>=0);
  if rc==1 {break;}
  assert!(std::time::Instant::now()<end,"release did not arrive");
 }
 worker.join().unwrap();
 let zero=AtomicU32::new(0);
 assert_eq!(unsafe{mos_role_wait_word(zero.as_ptr(),0,4096)},1);
 println!("PASS actual CPU release; WAITPKG={}",(core::arch::x86_64::__cpuid(0).eax >= 7 && core::arch::x86_64::__cpuid_count(7, 0).ecx & (1 << 5) != 0));
}
'''
 (p/'host.rs').write_text(harness)
 subprocess.run(['rustc','--edition=2021','-O',str(p/'host.rs'),'-o',str(p/'host')],check=True)
 subprocess.run([str(p/'host')],check=True)