//! Native entrypoints for the same Hugging Face tokenizer used by SGLang.
//! The host serializes calls; no tokenizer algorithm or vocabulary is authored.
use serde::Serialize;
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex, OnceLock};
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
    /// Exact immutable tokenizer borrowed by this stream. A later Image
    /// rebind cannot change the vocabulary used to finish this Request.
    tokenizer: &'static Tokenizer,
}
/// The Image's own name, per binding, written at `mos_text_init`. A request
/// that names a model is answered from this table, so the names a build can
/// serve come from the Images it binds rather than from this component.
static NAMES: Mutex<Vec<Option<String>>> = Mutex::new(Vec::new());

/// One owned immutable input and the upstream tokenizer it produced. The
/// source outlives the FFI caller, and several binding entries can name this
/// same record without reparsing the model's identical tokenizer JSON.
#[derive(Clone)]
struct BoundTokenizer {
    source: Arc<[u8]>,
    tokenizer: &'static Tokenizer,
}
/// The existing per-Image binding table. Byte-identical immutable inputs share
/// the same upstream tokenizer; distinct inputs and every Request's decoder
/// state remain independent. No separate tokenizer cache or data digest.
static TOKENIZERS: OnceLock<Mutex<Vec<Option<BoundTokenizer>>>> = OnceLock::new();

fn tokenizers() -> &'static Mutex<Vec<Option<BoundTokenizer>>> {
    TOKENIZERS.get_or_init(|| Mutex::new(Vec::new()))
}
static REQUESTS: Mutex<Vec<Option<Request>>> = Mutex::new(Vec::new());

// The host library keeps its normal OS backend. Only the role staticlib
// provides std's libc entropy call through the same upstream hardware backend.
#[cfg(feature="freestanding")]
mod entropy;

/// `mos_text_alloc`: a `bytes`-sized buffer the caller owns, freed with
/// `mos_text_free`.
#[no_mangle]
pub extern "C" fn mos_text_alloc(bytes: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(bytes);
    let pointer = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    pointer
}
/// # Safety
/// `pointer` must be a live allocation from `mos_text_alloc(bytes)` and must
/// not be used or freed again after this call.
#[no_mangle]
pub unsafe extern "C" fn mos_text_free(pointer: *mut u8, bytes: usize) {
    drop(Vec::from_raw_parts(pointer, 0, bytes));
}
/// # Safety
/// `json` must remain readable for `bytes` bytes and `name` for `name_bytes`
/// for this serialized call.
#[no_mangle]
pub unsafe extern "C" fn mos_text_init(
    json: *const u8,
    bytes: usize,
    slots: usize,
    binding: usize,
    name: *const u8,
    name_bytes: usize,
) -> i32 {
    if slots == 0 || binding == 0 || u32::try_from(slots).is_err() {
        return -7;
    }
    tokenizers::utils::parallelism::set_parallelism(false);
    let input = std::slice::from_raw_parts(json, bytes);
    // The host serializes initializers. Drop the table lock before cold
    // parsing, so a table lookup never holds an initializer's parse lock.
    let shared = tokenizers().lock().unwrap().iter().flatten()
        .find(|bound| bound.source.as_ref() == input).cloned();
    let bound = match shared {
        Some(bound) => bound,
        None => {
            let tokenizer = match Tokenizer::from_bytes(input) {
                Ok(value) => value,
                Err(_) => return -1,
            };
            BoundTokenizer {
                source: Arc::from(input),
                tokenizer: Box::leak(Box::new(tokenizer)),
            }
        }
    };
    let mut table = tokenizers().lock().unwrap();
    if table.len() < binding {
        table.resize_with(binding, || None);
    }
    table[binding - 1] = Some(bound);
    drop(table);
    // The name is what a request may ask for; an Image that states none is
    // reachable only by naming nothing or by its binding.
    let named = if name_bytes == 0 {
        None
    } else {
        std::str::from_utf8(std::slice::from_raw_parts(name, name_bytes))
            .ok()
            .map(str::to_owned)
    };
    let mut names = NAMES.lock().unwrap();
    if names.len() < binding {
        names.resize_with(binding, || None);
    }
    names[binding - 1] = named;
    drop(names);
    mos_text_http_reserve(slots)
}

/// The tokenizer bound to one Image, cloned so a caller holds it across a
/// call without keeping the table locked.
fn tokenizer(binding: usize) -> Option<&'static Tokenizer> {
    if binding == 0 {
        return None;
    }
    tokenizers().lock().unwrap().get(binding - 1).and_then(Option::as_ref).map(|bound| bound.tokenizer)
}
/// Owner checks this only after its encoder/network Ops are fenced. A
/// terminal publication retains its decoder until the explicit HTTP drop.
#[no_mangle]
pub extern "C" fn mos_text_live() -> u32 {
    REQUESTS.lock().unwrap().iter().filter(|request| request.is_some()).count() as u32
}
/// # Safety
/// `text` must be readable for `bytes` bytes; `output` must be writable for
/// `capacity` aligned u32 values and must not overlap the input.
#[no_mangle]
pub unsafe extern "C" fn mos_text_encode(
    text: *const u8,
    bytes: usize,
    output: *mut u32,
    capacity: usize,
    binding: usize,
) -> i32 {
    let tokenizer = match tokenizer(binding) {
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
/// `mos_text_reset`: open a fresh decode stream for `binding` in `slot`, which
/// replaces whatever that slot held.
#[no_mangle]
pub extern "C" fn mos_text_reset(slot: usize, binding: usize) -> i32 {
    let tokenizer = match tokenizer(binding) {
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
        tokenizer,
    });
    0
}
/// # Safety
/// `output` must be writable for `capacity` bytes during this serialized call.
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
        let complete = match request.tokenizer.decode(&request.ids, true) {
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
/// TSC ticks per second, as the boot calibrated it. Zero until the platform
/// hands it over through `mos_text_clock_rate`; a profile taken before then would add
/// ticks to a field that claims nanoseconds, so `clock` divides by it and
/// returns 0 while it is unknown.
static CLOCK_HZ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn clock() -> u64 {
    if !PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    let hz = CLOCK_HZ.load(std::sync::atomic::Ordering::Relaxed);
    if hz == 0 {
        return 0;
    }
    // Safety: `rdtsc` reads a counter and has no memory effect.
    let ticks = unsafe { core::arch::x86_64::_rdtsc() };
    // Both quotients before any addition, as the boot's own ns figure does:
    // `hz` is ~3e9, so `ticks * 1e9` would overflow a u64 after 6 s.
    (ticks / hz) * 1_000_000_000 + (ticks % hz) * 1_000_000_000 / hz
}
fn account(component: usize, begin: u64) {
    if begin != 0 {
        PROFILE.lock().unwrap()[component] += clock().saturating_sub(begin);
    }
}
/// `mos_text_clock_rate`: the calibrated TSC rate, so a profile's four
/// fields are nanoseconds rather than raw ticks. The platform owns the PIT
/// calibration and this role owns no platform access, so the rate is pushed
/// once at boot; until then `clock` reports 0 and no field accrues.
#[no_mangle]
pub extern "C" fn mos_text_clock_rate(hz: u64) {
    CLOCK_HZ.store(hz, std::sync::atomic::Ordering::Relaxed);
}
/// # Safety
/// `output` must be writable and aligned for four u64 values.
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
/// # Safety
/// `body` must be readable for `bytes` bytes; `output` must be writable for
/// `capacity` bytes and must not overlap the body. Calls are serialized.
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_prepare(
    body: *const u8,
    bytes: usize,
    output: *mut u8,
    capacity: usize,
    binding: usize,
) -> i32 {
    let start = clock();
    let tokenizer = match tokenizer(binding) {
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
        Some(value) => match u32::try_from(value) {
            Ok(value) if value > 0 => value as usize,
            _ => return -1,
        },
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
        if texts.is_empty() {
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
        if rows.is_empty() {
            return -7;
        }
        match rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .and_then(|value| u32::try_from(value).ok())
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
    if encoded.iter().any(|e| e.is_empty()) {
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
    // No Request IDs or decoder state belong to the encoder. The owner
    // validates and adopts these rows only after the CPU Op's completion.
    for encoding in &encoded {
        for word in [0, encoding.len() as u32, budget as u32] {
            wire.extend_from_slice(&word.to_le_bytes());
        }
        for word in encoding {
            wire.extend_from_slice(&word.to_le_bytes());
        }
    }
    std::ptr::copy_nonoverlapping(wire.as_ptr(), output, wire.len());
    account(2, start);
    wire.len() as i32
}

/// Reserve decoder credits for the owner's serving table, from the existing
/// text heap. Growth preserves every live stream and ID; a smaller request
/// never shrinks the table. A refused allocation changes no logical credit.
#[no_mangle]
pub extern "C" fn mos_text_http_reserve(slots: usize) -> i32 {
    if slots == 0 || u32::try_from(slots).is_err() { return -7; }
    let mut requests = REQUESTS.lock().unwrap();
    let additional = slots.saturating_sub(requests.len());
    if requests.try_reserve_exact(additional).is_err() { return -11; }
    if additional != 0 { requests.resize_with(slots, || None); }
    0
}

/// Decoder credits belong to this text Model. Reading them does not adopt IDs
/// or retain an encoder mailbox while another Model may need that CPU port.
#[no_mangle]
pub extern "C" fn mos_text_http_available() -> usize {
    REQUESTS.lock().unwrap().iter().filter(|entry| entry.is_none()).count()
}

/// # Safety
/// `wire` must be writable for `bytes` bytes during this serialized owner call.
/// It contains the fenced result of `mos_text_http_prepare`, not live IDs.
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_adopt(wire: *mut u8, bytes: usize, binding: usize) -> i32 {
    let start = clock();
    let tokenizer = match tokenizer(binding) {
        Some(value) => value,
        None => return -2,
    };
    if bytes < 16 || !bytes.is_multiple_of(4) {
        return -1;
    }
    let wire = std::slice::from_raw_parts_mut(wire, bytes);
    let words = bytes / 4;
    let word =
        |at: usize| u32::from_le_bytes(wire[at * 4..at * 4 + 4].try_into().unwrap()) as usize;
    let count = word(3);
    if word(0) != 0x31534f4d || word(1) != 9 || word(2) != bytes - 16 || count == 0 || count > (words - 4) / 4
    {
        return -1;
    }
    let mut rows = vec![(0, 0); count];
    let mut at = 4;
    for row in rows.iter_mut().take(count) {
        if words - at < 3 {
            return -1;
        }
        let tokens = word(at + 1);
        let budget = word(at + 2);
        if word(at) != 0
            || tokens == 0
            || budget == 0
            || tokens > words - at - 3
        {
            return -1;
        }
        let end = at + 3 + tokens;
        *row = (at, budget);
        at = end;
    }
    if at != words {
        return -1;
    }
    let mut requests = REQUESTS.lock().unwrap();
    let mut slots = Vec::with_capacity(count);
    for (slot, request) in requests.iter().enumerate() {
        if request.is_none() {
            slots.push(slot);
            if slots.len() == count {
                break;
            }
        }
    }
    if slots.len() != count {
        return -11; // EAGAIN: no owner table or prepared wire changed.
    }
    // Preflight every row and all ID credit before changing either the wire
    // or the owner table. A second adoption rejects the now-nonzero row IDs.
    for (index, &(at, budget)) in rows.iter().take(count).enumerate() {
        let slot = slots[index];
        wire[at * 4..at * 4 + 4].copy_from_slice(&(slot as u32 + 1).to_le_bytes());
        requests[slot] = Some(Request {
            stream: tokenizer.decode_stream(true),
            ids: Vec::new(),
            text: String::new(),
            index,
            budget,
            tokenizer,
        });
    }
    account(2, start);
    bytes as i32
}
#[derive(Serialize)]
struct SseFinish {
    #[serde(skip_serializing_if = "Option::is_none")]
    length: Option<usize>,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct SseMeta {
    completion_tokens: usize,
    finish_reason: Option<SseFinish>,
}

#[derive(Serialize)]
struct SseEvent<'a> {
    index: usize,
    meta_info: SseMeta,
    output_ids: &'a [u32],
    text: &'a str,
}

/// Counts above capacity report required bytes, not copied bytes. Ops 18/19
/// render current state without consuming another token.
/// # Safety
/// `output` must be writable for `capacity` bytes during this serialized call.
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_event(
    id: u32,
    op: u32,
    sequence: u32,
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
        let sequence = sequence as usize;
        if sequence == request.ids.len() && request.ids.last() == Some(&value) {
            // Same publication retried after an allocation/framing refusal.
        } else if sequence == request.ids.len() + 1 && request.ids.len() < request.budget {
            let start = clock();
            request.ids.push(value);
            match request.stream.step(value) {
                Ok(Some(chunk)) => request.text.push_str(&chunk),
                Ok(None) => (),
                Err(_) => return -6,
            }
            if request.ids.len() == request.budget {
                let complete = match request.tokenizer.decode(&request.ids, true) {
                    Ok(value) => value,
                    Err(_) => return -6,
                };
                request.text = complete;
            }
            account(1, start);
        } else {
            return -6;
        }
    } else if !matches!(op, 17 | 18 | 19) {
        return -6;
    }
    let start = clock();
    let finish_reason = if matches!(op, 17 | 19) {
        Some(SseFinish {
            length: (value == 0).then_some(request.ids.len()),
            kind: if value == 0 { "length" } else { "abort" },
        })
    } else {
        None
    };
    let data = SseEvent {
        index: request.index,
        meta_info: SseMeta {
            completion_tokens: request.ids.len(),
            finish_reason,
        },
        output_ids: &request.ids,
        text: &request.text,
    };
    // Serialize borrowed state straight into the bridge's reusable buffer.
    // The normal path needs no intermediate JSON allocation. On a size
    // refusal serde_json measures the actual frame for the owner's growth;
    // the subsequent render-only call keeps this exact decoder state.
    let mut writer = Cursor::new(std::slice::from_raw_parts_mut(output, capacity));
    if writer.write_all(b"data: ").is_err()
        || serde_json::to_writer(&mut writer, &data).is_err()
        || writer.write_all(b"\n\n").is_err()
    {
        return serde_json::to_vec(&data)
            .ok()
            .and_then(|bytes| bytes.len().checked_add(8))
            .and_then(|bytes| i32::try_from(bytes).ok())
            .unwrap_or(-5);
    }
    let bytes = writer.position() as i32;
    // The HTTP owner still has to publish this terminal event and run cleanup.
    // Releasing here lets another owner reuse the ID before the old owner's
    // drop call, which would erase the new request. Only http_drop releases it.
    if matches!(op, 17 | 19) && PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        PROFILE.lock().unwrap()[3] += 1;
    }
    account(2, start);
    bytes
}
/// `mos_text_http_drop`: release the decoder `id` (one-based) names, so the
/// slot can be credited to a later request.
#[no_mangle]
pub extern "C" fn mos_text_http_drop(id: u32) {
    if let Some(slot) = id.checked_sub(1) {
        if let Some(value) = REQUESTS.lock().unwrap().get_mut(slot as usize) {
            *value = None;
        }
    }
}

/// Which of the text component's tokenizer bindings serves a request.
///
/// The Image decides, not this component. Each binding's name was written at
/// `mos_text_init`, so a request naming a bound Image gets that Image's
/// binding, and a request naming nothing gets `binding`, the Image the
/// connection belongs to. A name no binding carries is refused rather than
/// guessed.
///
/// # Safety
/// Body is readable for `bytes`; the serialized encoder owns it.
#[no_mangle]
pub unsafe extern "C" fn mos_text_http_image(body:*const u8,bytes:usize,binding:u32)->i32 {
    let body:serde_json::Value=match serde_json::from_slice(std::slice::from_raw_parts(body,bytes)) {
        Ok(value)=>value,Err(_)=>return -1,
    };
    let names=NAMES.lock().unwrap();
    // A binding the Image does not carry is an Image error, not a request one.
    if binding == 0 || names.len() < binding as usize { return -1; }
    let wanted=match body.get("model").or_else(||body.get("model_id")) {
        // An unstated model is this Image's own, which is the common case in
        // the loopback: the request arrives on the connection the Image owns.
        None|Some(serde_json::Value::Null)=>return binding as i32,
        Some(serde_json::Value::String(name))=>name,
        _=>return -1,
    };
    for (index,name) in names.iter().enumerate() {
        if name.as_deref().is_some_and(|bound| bound.eq_ignore_ascii_case(wanted)) {
            return (index+1) as i32;
        }
    }
    -1
}

#[cfg(test)]
mod tests;
