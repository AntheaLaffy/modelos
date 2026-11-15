// SPDX-License-Identifier: MIT
//! Compare owner CPU partition choices with the original independent C++
//! scheduler functions. No CUDA context, GPU launch or model claim is made.
use modelos_core::models::qwen3::native as native;
use native::{flashinfer_plan::*, Error};
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn invalid_requests_and_unadmitted_resources_never_produce_a_plan() {
    assert_eq!(partition_pages(0, 8, &[129], 128), Err(Error::Invalid));
    assert_eq!(partition_pages(680, 0, &[129], 128), Err(Error::Invalid));
    assert_eq!(partition_pages(680, 8, &[], 128), Err(Error::Invalid));
    assert!(partition_pages(680, 8, &[1; MAX_REQUESTS], 128).is_ok());
    assert_eq!(partition_pages(680, 8, &[1; MAX_REQUESTS+1], 128), Err(Error::Invalid));
    assert_eq!(
        partition_pages(680, 8, &[u32::MAX], 128),
        Err(Error::Bounds)
    );
    assert_eq!(
        partition_prefill(42, &[256], &[], 128, 256),
        Err(Error::Invalid)
    );
    assert_eq!(
        partition_prefill(42, &[256], &[128, 128], 128, 256),
        Err(Error::Invalid)
    );
    assert_eq!(
        partition_prefill(42, &[256], &[128], 0, 256),
        Err(Error::Invalid)
    );
    assert_eq!(
        partition_prefill(42, &[256], &[u32::MAX], 128, 256),
        Err(Error::Bounds)
    );
}

fn original_function(source: &str, name: &str, template: bool) -> String {
    let start = source
        .find(&format!("inline auto {name}"))
        .expect("original scheduler function absent");
    let brace = start + source[start..].find('{').unwrap();
    let mut depth = 1;
    let mut end = brace + 1;
    while depth > 0 {
        match source.as_bytes()[end] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        end += 1;
    }
    format!(
        "{}{}\n",
        if template {
            "template <typename IdType>\n"
        } else {
            ""
        },
        &source[start..end]
    )
}

#[test]
fn matches_original_scheduler_on_1024_resource_and_length_combinations() {
    let Ok(path) = std::env::var("MODELOS_NATIVE_FLASHINFER_SCHEDULER") else {
        eprintln!(
            "SKIP external original FlashInfer scheduler absent; portable rejection tests run"
        );
        return;
    };
    let source = fs::read_to_string(path).unwrap();
    let directory = std::env::temp_dir().join(format!("modelos-fi-plan-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let cpp = directory.join("reference.cpp");
    let binary = directory.join("reference");
    let prefix = r#"#include <algorithm>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <type_traits>
#include <vector>
template<class A,class B> auto max(A a,B b){using T=std::common_type_t<A,B>;return std::max<T>(a,b);}
template<class A,class B> auto ceil_div(A a,B b){return (a+b-1)/b;}
"#;
    let main = r#"
int main(){unsigned mode,n,budget,width,minimum;while(std::cin>>mode>>n>>budget>>width>>minimum){std::vector<int32_t> pages(n);for(auto &x:pages)std::cin>>x;if(mode==0){auto [chunk,count]=PartitionPagedKVCacheBinarySearchMinNumPagePerBatch(budget,width,pages,minimum);std::cout<<chunk<<" "<<count<<"\n";}else{std::vector<int64_t> q(n),kv(pages.begin(),pages.end());for(auto &x:q)std::cin>>x;auto [split,chunk]=PrefillBinarySearchKVChunkSize(false,budget,q,kv,width,minimum);std::cout<<split<<" "<<chunk<<"\n";}}}
"#;
    fs::write(
        &cpp,
        format!(
            "{prefix}{}{}{main}",
            original_function(
                &source,
                "PartitionPagedKVCacheBinarySearchMinNumPagePerBatch",
                true
            ),
            original_function(&source, "PrefillBinarySearchKVChunkSize", false)
        ),
    )
    .unwrap();
    let built = Command::new("c++")
        .args(["-std=c++17", "-O2"])
        .arg(&cpp)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let mut seed = 7u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    let mut input = String::new();
    let mut expected = Vec::new();
    for _ in 0..512 {
        let n = (next() % 64 + 1) as usize;
        let pages: Vec<_> = (0..n).map(|_| next() % 1153).collect();
        let budget = next() % 3000 + 1;
        let heads = next() % 16 + 1;
        let minimum = [1, 128, 256][(next() % 3) as usize];
        input += &format!("0 {n} {budget} {heads} {minimum}");
        for v in &pages {
            input += &format!(" {v}");
        }
        input.push('\n');
        let (a, b) = partition_pages(budget, heads, &pages, minimum).unwrap();
        expected.push((u64::from(a), u64::from(b)));
        let q: Vec<_> = (0..n).map(|_| next() % 2049).collect();
        let budget = next() % 512 + 1;
        let tile = [16, 64, 128][(next() % 3) as usize];
        input += &format!("1 {n} {budget} {tile} {minimum}");
        for v in pages.iter().chain(&q) {
            input += &format!(" {v}");
        }
        input.push('\n');
        let (a, b) = partition_prefill(budget, &q, &pages, tile, minimum).unwrap();
        expected.push((u64::from(a), u64::from(b)));
    }
    // File stdin avoids filling both ends of a pipe while C++ returns all cases.
    let inputs = directory.join("input.txt");
    fs::File::create(&inputs)
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = Command::new(&binary)
        .stdin(Stdio::from(fs::File::open(&inputs).unwrap()))
        .output()
        .unwrap();
    assert!(output.status.success());
    let observed: Vec<_> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let v: Vec<u64> = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            (v[0], v[1])
        })
        .collect();
    assert_eq!(observed, expected);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn complete_plan_admission_is_atomic_and_workspace_bounded() {
    let r = Resources {
        multiprocessors: 170,
        decode_blocks_per_sm: 9,
    };
    assert!(prefill_plan(&[8193], &[128], r).is_err());
    assert!(prefill_plan(&[1, 1], &[128], r).is_err());
    assert!(decode_plan(&[1153], r).is_err());
    assert!(decode_plan(
        &[1],
        Resources {
            multiprocessors: 0,
            ..r
        }
    )
    .is_err());
    let plan = prefill_plan(&[513], &[513], r).unwrap();
    assert!(plan.split_kv());
    assert_eq!(plan.jobs(), 36);
    let mut buffer = vec![0x5a; plan.integer_bytes()];
    assert_eq!(
        plan.materialize(&mut buffer, plan.floating_bytes() - 1),
        Err(Error::Bounds)
    );
    assert!(buffer.iter().all(|&b| b == 0x5a));
    let n = buffer.len();
    assert_eq!(
        plan.materialize(&mut buffer[..n - 1], plan.floating_bytes()),
        Err(Error::Bounds)
    );
    assert!(buffer.iter().all(|&b| b == 0x5a));
    let mut maximum_float = 0;
    // Live mixed Request lengths, including prefix-only/zero-query rows and
    // resource changes. Guard bytes and workspace ownership survive admission.
    for sm in [1, 4, 17, 170, 1024] {
        for batch in [1, 3, 5, 32, 64, 128] {
            let q: Vec<_> = (0..batch).map(|i| (i % 3 * 31 + 1) as u32).collect();
            let kv: Vec<_> = (0..batch).map(|i| (i * 113 % 1153) as u32).collect();
            let resources = Resources {
                multiprocessors: sm,
                ..r
            };
            for plan in [
                prefill_plan(&q, &kv, resources).unwrap(),
                decode_plan(&kv, resources).unwrap(),
            ] {
                maximum_float = maximum_float.max(plan.floating_bytes());
                let mut guarded = vec![0xa5; plan.integer_bytes() + 16];
                plan.materialize(&mut guarded[..plan.integer_bytes()], plan.floating_bytes())
                    .unwrap();
                assert_eq!(&guarded[plan.integer_bytes()..], &[0xa5; 16]);
            }
        }
    }
    assert!(
        maximum_float <= 128 << 20,
        "model's existing partial workspace exceeded"
    );
}

#[test]
fn materialized_plans_match_actual_original_driver_inventory() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_ATTENTION_INVENTORY") else {
        eprintln!("SKIP original attention inventory absent; portable planner tests run");
        return;
    };
    // Preserve and compare only fields written by the original CPU planner.
    // Workspace alignment gaps and the unused tail of decode o_indptr are
    // deliberately excluded; they are uninitialized upstream, not templates.
    let script = r#"
import json, pathlib, sys
p=pathlib.Path(sys.argv[1]);inv=json.loads((p/'inventory.json').read_text());w=inv['workload']
assert inv['pass_'] and w['pass_']
for r in w['records']:
 kind,b,q,k=r['case']
 for name,meta in r['plans'].items():
  a=meta['plan'];buf=(p/meta['int_file']).read_bytes()
  mask=bytearray(len(buf));jobs=a[0]
  def field(off,count,width=4):mask[off:off+count*width]=b'\1'*(count*width)
  if name=='decode':
   field(a[3],jobs);field(a[4],jobs);field(a[5],b+1);field(a[7],1)
   if a[9]:field(a[6],jobs,1)
  else:
   for i in [4,5,6]:field(a[i],jobs)
   field(a[8],b+1);field(a[9],1)
   if a[14]:field(a[7],b*q+1)
  print(int(name=='decode'),b,q,k if name!='ragged' else q,w['device_cores'],len(a),*a,buf.hex(),mask.hex())
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(&root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hex = |s: &str| -> Vec<u8> {
        s.as_bytes()
            .chunks_exact(2)
            .map(|v| u8::from_str_radix(std::str::from_utf8(v).unwrap(), 16).unwrap())
            .collect()
    };
    let mut count = 0;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let mut fields = line.split_whitespace();
        let mut next = || fields.next().unwrap().parse::<u64>().unwrap();
        let decode = next() != 0;
        let batch = next() as usize;
        let q = next() as u32;
        let kv = next() as u32;
        let resources = Resources {
            multiprocessors: next() as u32,
            decode_blocks_per_sm: 9,
        };
        let n = next() as usize;
        let expected: Vec<_> = (0..n).map(|_| next()).collect();
        let original = hex(fields.next().unwrap());
        let mask = hex(fields.next().unwrap());
        let plan = if decode {
            decode_plan(&vec![kv; batch], resources).unwrap()
        } else {
            prefill_plan(&vec![q; batch], &vec![kv; batch], resources).unwrap()
        };
        assert_eq!(
            plan.info(),
            expected,
            "decode={decode}, b={batch} q={q} kv={kv}"
        );
        let mut result = vec![0; plan.integer_bytes()];
        plan.materialize(&mut result, plan.floating_bytes())
            .unwrap();
        for (at, &m) in mask.iter().enumerate() {
            if m != 0 {
                assert_eq!(
                    result.get(at),
                    Some(&original[at]),
                    "integer byte {at}: decode={decode}, b={batch} q={q} kv={kv}"
                );
            }
        }
        count += 1;
    }
    assert!(
        [18, 20].contains(&count),
        "unexpected producer plan coverage"
    );
}

#[test]
fn mixed_request_schedules_match_original_cpp_materialization() {
    let Ok(path) = std::env::var("MODELOS_NATIVE_FLASHINFER_SCHEDULER") else {
        return;
    };
    let path = std::path::Path::new(&path);
    let source = fs::read_to_string(path).unwrap();
    let utils =
        fs::read_to_string(path.parent().unwrap().parent().unwrap().join("utils.cuh")).unwrap();
    // The tile function's explicit return type differs from auto functions.
    let utils = utils.replace(
        "inline uint32_t FA2DetermineCtaTileQ",
        "inline auto FA2DetermineCtaTileQ",
    );
    let directory =
        std::env::temp_dir().join(format!("modelos-fi-schedule-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let cpp = directory.join("reference.cpp");
    let binary = directory.join("reference");
    let prefix = r#"#include <algorithm>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <type_traits>
#include <vector>
#include <limits>
#include <sstream>
#include <stdexcept>
template<class A,class B> auto max(A a,B b){using T=std::common_type_t<A,B>;return std::max<T>(a,b);}
template<class A,class B> auto ceil_div(A a,B b){return (a+b-1)/b;}
std::pair<int,int> GetCudaComputeCapability(){return {12,0};}
constexpr int cudaDevAttrMaxSharedMemoryPerBlockOptin=0;
void cudaGetDevice(int *p){*p=0;}
void cudaDeviceGetAttribute(int *p,int,int){*p=101376;}
#define FLASHINFER_ERROR(...) throw std::runtime_error("bad input")
#define FLASHINFER_CHECK(a,...) if(!(a)) throw std::runtime_error("bad input")
"#;
    let main = r#"
void out(const std::vector<int32_t>& v){std::cout<<v.size();for(auto x:v)std::cout<<" "<<x;std::cout<<"\n";}
int main(){unsigned n,sm;while(std::cin>>n>>sm){std::vector<int32_t> q(n+1,0),kv(n+1,0);for(unsigned i=0;i<n;i++){int x;std::cin>>x;q[i+1]=q[i]+x;}for(unsigned i=0;i<n;i++){int x;std::cin>>x;kv[i+1]=kv[i]+x;}
auto [split,jobs,padded,tile,chunk,request,qt,kt,merge,output]=PrefillSplitQOKVIndptr(q.data(),kv.data(),q[n],n,16,8,128,1,2*sm/8,false,-1,-1,false,0,128,2);
std::cout<<split<<" "<<jobs<<" "<<padded<<" "<<tile<<" "<<chunk<<"\n";out(request);out(qt);out(kt);out(merge);out(output);
}}
"#;
    fs::write(
        &cpp,
        format!(
            "{prefix}{}{}{}{main}",
            original_function(&source, "PrefillBinarySearchKVChunkSize", false),
            original_function(&utils, "FA2DetermineCtaTileQ", false),
            original_function(&source, "PrefillSplitQOKVIndptr", true)
        ),
    )
    .unwrap();
    let built = Command::new("c++")
        .args(["-std=c++17", "-O2"])
        .arg(&cpp)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let mut input = String::new();
    let mut plans = Vec::new();
    let mut seed = 99u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    for _ in 0..256 {
        let batch = (next() % 64 + 1) as usize;
        let sm = [1, 4, 17, 170, 1024][next() as usize % 5];
        let mut q: Vec<_> = (0..batch).map(|_| next() % 129).collect();
        if q.iter().all(|&x| x == 0) {
            q[0] = 1;
        }
        let kv: Vec<_> = (0..batch).map(|_| next() % 1153).collect();
        input += &format!("{batch} {sm}");
        for v in q.iter().chain(&kv) {
            input += &format!(" {v}");
        }
        input.push('\n');
        plans.push(
            prefill_plan(
                &q,
                &kv,
                Resources {
                    multiprocessors: sm,
                    decode_blocks_per_sm: 9,
                },
            )
            .unwrap(),
        );
    }
    let inputs = directory.join("input.txt");
    fs::write(&inputs, input).unwrap();
    let output = Command::new(&binary)
        .stdin(Stdio::from(fs::File::open(&inputs).unwrap()))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::str::from_utf8(&output.stdout).unwrap();
    let mut lines = text.lines();
    for plan in plans {
        let parse =
            |s: &str| -> Vec<u64> { s.split_whitespace().map(|x| x.parse().unwrap()).collect() };
        let summary = parse(lines.next().unwrap());
        assert_eq!(
            summary,
            vec![
                u64::from(plan.split_kv()),
                plan.jobs() as u64,
                plan.jobs() as u64,
                plan.tile_q() as u64,
                {
                    let mut b = vec![0; plan.integer_bytes()];
                    plan.materialize(&mut b, plan.floating_bytes()).unwrap();
                    u32::from_le_bytes(b[plan.info()[9] as usize..][..4].try_into().unwrap()) as u64
                }
            ]
        );
        let mut b = vec![0; plan.integer_bytes()];
        plan.materialize(&mut b, plan.floating_bytes()).unwrap();
        for index in [4, 5, 6, 7, 8] {
            let expected = parse(lines.next().unwrap());
            if index == 7 && !plan.split_kv() {
                continue;
            }
            let offset = plan.info()[index] as usize;
            let observed: Vec<_> = b[offset..offset + expected[0] as usize * 4]
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()) as u64)
                .collect();
            assert_eq!(observed, expected[1..], "metadata array {index}");
        }
    }
    assert_eq!(lines.next(), None);
    fs::remove_dir_all(directory).unwrap();
}
