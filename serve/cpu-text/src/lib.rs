//! C/Wasm entrypoints for the same Hugging Face tokenizer used by SGLang.
//! The host serializes calls; no tokenizer algorithm or vocabulary is authored.
use std::sync::{Mutex, OnceLock};
use tokenizers::{
    decoders::DecoderWrapper, models::ModelWrapper, normalizers::NormalizerWrapper,
    pre_tokenizers::PreTokenizerWrapper, processors::PostProcessorWrapper, tokenizer::DecodeStream,
    Tokenizer,
};

type Stream = DecodeStream<
    'static,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;
struct Request {
    stream: Stream,
    ids: Vec<u32>,
    text: String,
    index: usize,
    budget: usize,
}
static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
static REQUESTS: Mutex<Vec<Option<Request>>> = Mutex::new(Vec::new());

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn mos_random_fill(destination: *mut u8, bytes: usize) -> i32;
    fn mos_cpu_clock_ns() -> u64;
}
#[cfg(target_arch = "wasm32")]
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(
    destination: *mut u8,
    bytes: usize,
) -> Result<(), getrandom::Error> {
    if mos_random_fill(destination, bytes) == 0 {
        Ok(())
    } else {
        Err(getrandom::Error::UNSUPPORTED)
    }
}

#[no_mangle]
pub extern "C" fn mos_text_alloc(bytes: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(bytes);
    let pointer = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    pointer
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_free(pointer: *mut u8, bytes: usize) {
    drop(Vec::from_raw_parts(pointer, 0, bytes));
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_init(json: *const u8, bytes: usize, slots: usize) -> i32 {
    if slots == 0 || slots > 128 {
        return -7;
    }
    tokenizers::utils::parallelism::set_parallelism(false);
    let tokenizer = match Tokenizer::from_bytes(std::slice::from_raw_parts(json, bytes)) {
        Ok(value) => value,
        Err(_) => return -1,
    };
    if TOKENIZER.set(tokenizer).is_err() {
        return -2;
    }
    REQUESTS.lock().unwrap().resize_with(slots, || None);
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_encode(
    text: *const u8,
    bytes: usize,
    output: *mut u32,
    capacity: usize,
) -> i32 {
    let tokenizer = match TOKENIZER.get() {
        Some(value) => value,
        None => return -2,
    };
    let text = match std::str::from_utf8(std::slice::from_raw_parts(text, bytes)) {
        Ok(value) => value,
        Err(_) => return -3,
    };
    let encoded = match tokenizer.encode(text, true) {
        Ok(value) => value,
        Err(_) => return -4,
    };
    let ids = encoded.get_ids();
    if ids.len() > capacity {
        return -5;
    }
    std::ptr::copy_nonoverlapping(ids.as_ptr(), output, ids.len());
    ids.len() as i32
}
#[no_mangle]
pub extern "C" fn mos_text_reset(slot: usize) -> i32 {
    let tokenizer = match TOKENIZER.get() {
        Some(value) => value,
        None => return -2,
    };
    let mut requests = REQUESTS.lock().unwrap();
    let request = match requests.get_mut(slot) {
        Some(value) => value,
        None => return -7,
    };
    *request = Some(Request {
        stream: tokenizer.decode_stream(true),
        ids: Vec::new(),
        text: String::new(),
        index: 0,
        budget: 0,
    });
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_step(
    slot: usize,
    token: u32,
    final_token: u32,
    output: *mut u8,
    capacity: usize,
) -> i32 {
    let mut requests = REQUESTS.lock().unwrap();
    let request = match requests.get_mut(slot).and_then(Option::as_mut) {
        Some(value) => value,
        None => return -7,
    };
    let begin = request.text.len();
    request.ids.push(token);
    match request.stream.step(token) {
        Ok(Some(chunk)) => request.text.push_str(&chunk),
        Ok(None) => (),
        Err(_) => return -6,
    }
    if final_token != 0 {
        let complete = match TOKENIZER.get().unwrap().decode(&request.ids, true) {
            Ok(value) => value,
            Err(_) => return -6,
        };
        if !complete.starts_with(&request.text) {
            return -6;
        }
        request.text = complete;
    }
    let chunk = &request.text.as_bytes()[begin..];
    if chunk.len() > capacity {
        return -5;
    }
    std::ptr::copy_nonoverlapping(chunk.as_ptr(), output, chunk.len());
    let bytes = chunk.len();
    if final_token != 0 {
        requests[slot] = None;
    }
    bytes as i32
}

// HTTP uses the production JSON library; framing never enters the GPU engine.
static PROFILE: Mutex<[u64; 4]> = Mutex::new([0; 4]);
static PROFILE_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn clock() -> u64 {
    if !PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    #[cfg(target_arch = "wasm32")]
    {
        unsafe { mos_cpu_clock_ns() }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0
    }
}
fn account(component: usize, begin: u64) {
    if begin != 0 {
        PROFILE.lock().unwrap()[component] += clock().saturating_sub(begin);
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_profile(op: u32, output: *mut u64) {
    if op == 1 {
        *PROFILE.lock().unwrap() = [0; 4];
        PROFILE_ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if op == 0 {
        PROFILE_ENABLED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    std::ptr::copy_nonoverlapping(PROFILE.lock().unwrap().as_ptr(), output, 4);
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_open(
    body: *const u8,
    bytes: usize,
    output: *mut u8,
    capacity: usize,
) -> i32 {
    let start = clock();
    let tokenizer = match TOKENIZER.get() {
        Some(value) => value,
        None => return -2,
    };
    let body: serde_json::Value =
        match serde_json::from_slice(std::slice::from_raw_parts(body, bytes)) {
            Ok(value) => value,
            Err(_) => return -1,
        };
    let params = &body["sampling_params"];
    let budget = match params["max_new_tokens"].as_u64() {
        Some(value) if (1..=128).contains(&value) => value as usize,
        _ => return -1,
    };
    if body["stream"] != true || params["temperature"].as_f64().unwrap_or(0.0) != 0.0 {
        return -1;
    }
    let encoded: Vec<Vec<u32>> = if !body["text"].is_null() {
        let texts: Vec<&str> = match &body["text"] {
            serde_json::Value::String(value) => vec![value],
            serde_json::Value::Array(values) => match values
                .iter()
                .map(serde_json::Value::as_str)
                .collect::<Option<Vec<_>>>()
            {
                Some(value) => value,
                None => return -1,
            },
            _ => return -1,
        };
        if texts.is_empty() || texts.len() > 64 {
            return -7;
        }
        account(2, start);
        let start = clock();
        let values = match tokenizer.encode_batch(texts, true) {
            Ok(value) => value,
            Err(_) => return -4,
        };
        account(0, start);
        values
            .iter()
            .map(|value| value.get_ids().to_vec())
            .collect()
    } else {
        // The existing asynchronous ownership check uses worker-qualified IDs.
        // Timed service requests always use text and the branch above.
        let ids = match body["input_ids"].as_array() {
            Some(value) => value,
            None => return -1,
        };
        let rows: Vec<&Vec<serde_json::Value>> =
            if ids.first().is_some_and(serde_json::Value::is_number) {
                vec![ids]
            } else {
                match ids
                    .iter()
                    .map(serde_json::Value::as_array)
                    .collect::<Option<Vec<_>>>()
                {
                    Some(value) => value,
                    None => return -1,
                }
            };
        if rows.is_empty() || rows.len() > 64 {
            return -7;
        }
        match rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .filter(|value| *value < 151936)
                            .map(|value| value as u32)
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
        {
            Some(value) => value,
            None => return -1,
        }
    };
    let start = clock();
    if encoded.iter().any(|e| e.is_empty() || e.len() > 1024) {
        return -7;
    }
    let mut requests = REQUESTS.lock().unwrap();
    let slots: Vec<usize> = requests
        .iter()
        .enumerate()
        .filter_map(|(i, value)| value.is_none().then_some(i))
        .take(encoded.len())
        .collect();
    if slots.len() != encoded.len() {
        return -7;
    }
    let words = 4 + encoded.iter().map(|e| 3 + e.len()).sum::<usize>();
    if words * 4 > capacity {
        return -5;
    }
    let mut wire = Vec::with_capacity(words * 4);
    for word in [
        0x31534f4du32,
        9,
        (words as u32 - 4) * 4,
        encoded.len() as u32,
    ] {
        wire.extend_from_slice(&word.to_le_bytes());
    }
    for (index, (encoding, slot)) in encoded.iter().zip(slots).enumerate() {
        for word in [slot as u32 + 1, encoding.len() as u32, budget as u32] {
            wire.extend_from_slice(&word.to_le_bytes());
        }
        for word in encoding {
            wire.extend_from_slice(&word.to_le_bytes());
        }
        requests[slot] = Some(Request {
            stream: tokenizer.decode_stream(true),
            ids: Vec::new(),
            text: String::new(),
            index,
            budget,
        });
    }
    std::ptr::copy_nonoverlapping(wire.as_ptr(), output, wire.len());
    account(2, start);
    wire.len() as i32
}
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_event(
    id: u32,
    op: u32,
    value: u32,
    output: *mut u8,
    capacity: usize,
) -> i32 {
    let slot = match id.checked_sub(1) {
        Some(value) => value as usize,
        None => return -7,
    };
    let mut requests = REQUESTS.lock().unwrap();
    let request = match requests.get_mut(slot).and_then(Option::as_mut) {
        Some(value) => value,
        None => return -7,
    };
    if op == 16 {
        if request.ids.len() >= request.budget {
            return -6;
        }
        let start = clock();
        request.ids.push(value);
        match request.stream.step(value) {
            Ok(Some(chunk)) => request.text.push_str(&chunk),
            Ok(None) => (),
            Err(_) => return -6,
        }
        if request.ids.len() == request.budget {
            let complete = match TOKENIZER.get().unwrap().decode(&request.ids, true) {
                Ok(value) => value,
                Err(_) => return -6,
            };
            if !complete.starts_with(&request.text) {
                return -6;
            }
            request.text = complete;
        }
        account(1, start);
    } else if op != 17 {
        return -6;
    }
    let start = clock();
    let data = serde_json::json!({"index":request.index,"output_ids":request.ids,"text":request.text,"meta_info":{"completion_tokens":request.ids.len(),"finish_reason":if op==17 { if value==0 {serde_json::json!({"type":"length","length":request.ids.len()})}else{serde_json::json!({"type":"abort"})} }else{serde_json::Value::Null}}});
    let json = match serde_json::to_vec(&data) {
        Ok(value) => value,
        Err(_) => return -6,
    };
    if json.len() + 8 > capacity {
        return -5;
    }
    std::ptr::copy_nonoverlapping(b"data: ".as_ptr(), output, 6);
    std::ptr::copy_nonoverlapping(json.as_ptr(), output.add(6), json.len());
    std::ptr::copy_nonoverlapping(b"\n\n".as_ptr(), output.add(6 + json.len()), 2);
    // The HTTP owner still has to publish this terminal event and run cleanup.
    // Releasing here lets another owner reuse the ID before the old owner's
    // drop call, which would erase the new request. Only http_drop releases it.
    if op == 17 && PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        PROFILE.lock().unwrap()[3] += 1;
    }
    account(2, start);
    (json.len() + 8) as i32
}
#[no_mangle]
pub extern "C" fn mos_text_http_drop(id: u32) {
    if let Some(slot) = id.checked_sub(1) {
        if let Some(value) = REQUESTS.lock().unwrap().get_mut(slot as usize) {
            *value = None;
        }
    }
}
