//! Host API observation beside the existing CUPTI timeline. No device code.
use std::{collections::BTreeMap, ffi::{c_char, c_void}, fs::OpenOptions,
          io::Write, sync::{Mutex, atomic::{AtomicBool, Ordering}}};
type Ptr = *mut c_void;
unsafe extern "C" {
    fn dlsym(handle: Ptr, name: *const c_char) -> Ptr;
    fn pthread_self() -> usize;
    fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
}
fn original(name: &'static [u8]) -> Ptr {
    unsafe { dlsym(-1isize as Ptr, name.as_ptr().cast()) }
}
#[repr(C)]
struct Timespec { seconds: i64, nanos: i64 }
fn stamp() -> u128 {
    let mut time = Timespec { seconds: 0, nanos: 0 };
    unsafe { clock_gettime(1, &mut time); }
    time.seconds as u128*1_000_000_000+time.nanos as u128
}
fn record(fields: String) {
    if let Some(root) = std::env::var_os("MODELOS_STAGE_CAPTURE") {
        let path = std::path::Path::new(&root).join(format!("m1-api-{}.jsonl", std::process::id()));
        if let Ok(mut file) = OpenOptions::new().append(true).create(true).open(path) {
            let _ = file.write_all(format!("{{{fields}}}\n").as_bytes());
        }
    }
}
fn duration(field: &str, started: u128, status: i32) {
    record(format!("\"event\":\"{field}\",\"start_ns\":{started},\"end_ns\":{},\"status\":{status}", stamp()));
}
fn free() -> Option<usize> {
    let pointer = original(b"cudaMemGetInfo\0");
    if pointer.is_null() { return None; }
    let api: unsafe extern "C" fn(*mut usize, *mut usize) -> i32 = unsafe { std::mem::transmute(pointer) };
    let (mut available, mut total) = (0, 0);
    (unsafe { api(&mut available, &mut total) } == 0).then_some(available)
}
type Capture = (u128, Option<usize>);
static STREAMS: Mutex<BTreeMap<(usize, usize), Capture>> = Mutex::new(BTreeMap::new());
static GRAPHS: Mutex<BTreeMap<usize, Capture>> = Mutex::new(BTreeMap::new());

#[no_mangle]
pub unsafe extern "C" fn cudaGetDeviceCount(count: *mut i32) -> i32 {
    let api: unsafe extern "C" fn(*mut i32) -> i32 = std::mem::transmute(original(b"cudaGetDeviceCount\0"));
    let start = stamp(); let status = api(count);
    static SEEN: AtomicBool = AtomicBool::new(false);
    if status != 0 || !SEEN.swap(true, Ordering::Relaxed) { duration("driver_init_s", start, status); }
    status
}
#[no_mangle]
pub unsafe extern "C" fn cudaSetDevice(device: i32) -> i32 {
    let api: unsafe extern "C" fn(i32) -> i32 = std::mem::transmute(original(b"cudaSetDevice\0"));
    let start = stamp(); let status = api(device);
    static SEEN: AtomicBool = AtomicBool::new(false);
    if status != 0 || !SEEN.swap(true, Ordering::Relaxed) { duration("driver_init_s", start, status); }
    status
}
#[no_mangle]
pub unsafe extern "C" fn cudaHostAlloc(pointer: *mut Ptr, bytes: usize, flags: u32) -> i32 {
    let api: unsafe extern "C" fn(*mut Ptr, usize, u32) -> i32 = std::mem::transmute(original(b"cudaHostAlloc\0"));
    let start = stamp(); let status = api(pointer, bytes, flags);
    duration("pinned_staging_s", start, status); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaMallocHost(pointer: *mut Ptr, bytes: usize) -> i32 {
    let api: unsafe extern "C" fn(*mut Ptr, usize) -> i32 = std::mem::transmute(original(b"cudaMallocHost\0"));
    let start = stamp(); let status = api(pointer, bytes);
    duration("pinned_staging_s", start, status); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaHostRegister(pointer: Ptr, bytes: usize, flags: u32) -> i32 {
    let api: unsafe extern "C" fn(Ptr, usize, u32) -> i32 = std::mem::transmute(original(b"cudaHostRegister\0"));
    let start = stamp(); let status = api(pointer, bytes, flags);
    duration("pinned_staging_s", start, status); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaStreamBeginCapture(stream: Ptr, mode: i32) -> i32 {
    let api: unsafe extern "C" fn(Ptr, i32) -> i32 = std::mem::transmute(original(b"cudaStreamBeginCapture\0"));
    let memory = free(); let start = stamp(); let status = api(stream, mode);
    if status == 0 { STREAMS.lock().unwrap().insert((pthread_self(), stream as usize), (start, memory)); }
    status
}
#[no_mangle]
pub unsafe extern "C" fn cudaStreamBeginCaptureToGraph(stream: Ptr, graph: Ptr, dependencies: Ptr,
    dependency_data: Ptr, count: usize, mode: i32) -> i32 {
    let api: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, usize, i32) -> i32 =
        std::mem::transmute(original(b"cudaStreamBeginCaptureToGraph\0"));
    let memory = free(); let start = stamp();
    let status = api(stream, graph, dependencies, dependency_data, count, mode);
    if status == 0 { STREAMS.lock().unwrap().insert((pthread_self(), stream as usize), (start, memory)); }
    status
}
#[no_mangle]
pub unsafe extern "C" fn cudaStreamEndCapture(stream: Ptr, graph: *mut Ptr) -> i32 {
    let api: unsafe extern "C" fn(Ptr, *mut Ptr) -> i32 = std::mem::transmute(original(b"cudaStreamEndCapture\0"));
    let status = api(stream, graph);
    let capture = STREAMS.lock().unwrap().remove(&(pthread_self(), stream as usize));
    if status == 0 {
        if let Some(capture) = capture { GRAPHS.lock().unwrap().insert(*graph as usize, capture); }
    }
    status
}
fn instantiated(graph: Ptr, executable: Ptr, status: i32, began: u128) {
    let end = stamp();
    if status != 0 { return; }
    let capture = GRAPHS.lock().unwrap().remove(&(graph as usize));
    if capture.is_none() { return; }
    // Queries run after the real API has returned, outside CUPTI callbacks and
    // outside stream capture. Keep both raw free-memory samples; a delta is
    // incremental reservation, including shared pools and driver graph storage.
    let after = free();
    let memory = match (capture.and_then(|v| v.1), after) {
        (Some(before), Some(after)) => (before as i128-after as i128).to_string(),
        _ => "null".to_string(),
    };
    let start = capture.map(|v| v.0);
    record(format!("\"event\":\"graph\",\"source_graph\":\"{graph:p}\",\"executable\":\"{executable:p}\",\"start_ns\":{},\"end_ns\":{end},\"instantiate_start_ns\":{began},\"memory_bytes\":{memory},\"free_before_bytes\":{},\"free_after_bytes\":{},\"status\":{status}",
        start.map(|v| v.to_string()).unwrap_or("null".into()),
        capture.and_then(|v| v.1).map(|v| v.to_string()).unwrap_or("null".into()),
        after.map(|v| v.to_string()).unwrap_or("null".into())));
}
#[no_mangle]
pub unsafe extern "C" fn cudaGraphInstantiate(exec: *mut Ptr, graph: Ptr, flags: u64) -> i32 {
    let api: unsafe extern "C" fn(*mut Ptr, Ptr, u64) -> i32 = std::mem::transmute(original(b"cudaGraphInstantiate\0"));
    let start = stamp(); let status = api(exec, graph, flags);
    instantiated(graph, if status == 0 { *exec } else { std::ptr::null_mut() }, status, start); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaGraphInstantiateWithFlags(exec: *mut Ptr, graph: Ptr, flags: u64) -> i32 {
    let api: unsafe extern "C" fn(*mut Ptr, Ptr, u64) -> i32 = std::mem::transmute(original(b"cudaGraphInstantiateWithFlags\0"));
    let start = stamp(); let status = api(exec, graph, flags);
    instantiated(graph, if status == 0 { *exec } else { std::ptr::null_mut() }, status, start); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaGraphInstantiateWithParams(exec: *mut Ptr, graph: Ptr, params: Ptr) -> i32 {
    let api: unsafe extern "C" fn(*mut Ptr, Ptr, Ptr) -> i32 = std::mem::transmute(original(b"cudaGraphInstantiateWithParams\0"));
    let start = stamp(); let status = api(exec, graph, params);
    instantiated(graph, if status == 0 { *exec } else { std::ptr::null_mut() }, status, start); status
}
#[no_mangle]
pub unsafe extern "C" fn cudaGraphDestroy(graph: Ptr) -> i32 {
    let api: unsafe extern "C" fn(Ptr) -> i32 = std::mem::transmute(original(b"cudaGraphDestroy\0"));
    let status = api(graph);
    if status == 0 { GRAPHS.lock().unwrap().remove(&(graph as usize)); }
    status
}
