//! C/Wasm entrypoints for the same Hugging Face tokenizer used by SGLang.
//! The host serializes calls; no tokenizer algorithm or vocabulary is authored.
use std::sync::{Mutex, OnceLock};
use tokenizers::{Tokenizer, tokenizer::DecodeStream, models::ModelWrapper,
    normalizers::NormalizerWrapper, pre_tokenizers::PreTokenizerWrapper,
    processors::PostProcessorWrapper, decoders::DecoderWrapper};

type Stream = DecodeStream<'static, ModelWrapper, NormalizerWrapper,
    PreTokenizerWrapper, PostProcessorWrapper, DecoderWrapper>;
struct Request { stream: Stream, ids: Vec<u32>, text: String }
static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
static REQUESTS: Mutex<Vec<Option<Request>>> = Mutex::new(Vec::new());

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" { fn mos_random_fill(destination: *mut u8, bytes: usize) -> i32; }
#[cfg(target_arch = "wasm32")]
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(destination: *mut u8, bytes: usize) -> Result<(), getrandom::Error> {
    if mos_random_fill(destination, bytes) == 0 { Ok(()) }
    else { Err(getrandom::Error::UNSUPPORTED) }
}

#[no_mangle]
pub extern "C" fn mos_text_alloc(bytes: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(bytes);
    let pointer = buffer.as_mut_ptr(); std::mem::forget(buffer); pointer
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_free(pointer: *mut u8, bytes: usize) {
    drop(Vec::from_raw_parts(pointer, 0, bytes));
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_init(json: *const u8, bytes: usize, slots: usize) -> i32 {
    if slots == 0 || slots > 128 { return -7; }
    tokenizers::utils::parallelism::set_parallelism(false);
    let tokenizer = match Tokenizer::from_bytes(std::slice::from_raw_parts(json, bytes)) {
        Ok(value) => value, Err(_) => return -1,
    };
    if TOKENIZER.set(tokenizer).is_err() { return -2; }
    REQUESTS.lock().unwrap().resize_with(slots, || None); 0
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_encode(text: *const u8, bytes: usize, output: *mut u32, capacity: usize) -> i32 {
    let tokenizer = match TOKENIZER.get() { Some(value) => value, None => return -2 };
    let text = match std::str::from_utf8(std::slice::from_raw_parts(text, bytes)) {
        Ok(value) => value, Err(_) => return -3,
    };
    let encoded = match tokenizer.encode(text, true) { Ok(value) => value, Err(_) => return -4 };
    let ids = encoded.get_ids(); if ids.len() > capacity { return -5; }
    std::ptr::copy_nonoverlapping(ids.as_ptr(), output, ids.len()); ids.len() as i32
}
#[no_mangle]
pub extern "C" fn mos_text_reset(slot: usize) -> i32 {
    let tokenizer = match TOKENIZER.get() { Some(value) => value, None => return -2 };
    let mut requests = REQUESTS.lock().unwrap();
    let request = match requests.get_mut(slot) { Some(value) => value, None => return -7 };
    *request = Some(Request { stream: tokenizer.decode_stream(true), ids: Vec::new(), text: String::new() }); 0
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_step(slot: usize, token: u32, final_token: u32, output: *mut u8, capacity: usize) -> i32 {
    let mut requests = REQUESTS.lock().unwrap();
    let request = match requests.get_mut(slot).and_then(Option::as_mut) { Some(value) => value, None => return -7 };
    let begin = request.text.len(); request.ids.push(token);
    match request.stream.step(token) { Ok(Some(chunk)) => request.text.push_str(&chunk), Ok(None) => (), Err(_) => return -6 }
    if final_token != 0 {
        let complete = match TOKENIZER.get().unwrap().decode(&request.ids, true) { Ok(value) => value, Err(_) => return -6 };
        if !complete.starts_with(&request.text) { return -6; }
        request.text = complete;
    }
    let chunk = &request.text.as_bytes()[begin..]; if chunk.len() > capacity { return -5; }
    std::ptr::copy_nonoverlapping(chunk.as_ptr(), output, chunk.len()); let bytes = chunk.len();
    if final_token != 0 { requests[slot] = None; } bytes as i32
}
