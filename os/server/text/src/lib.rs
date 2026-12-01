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
/// One owned immutable input and the upstream tokenizer it produced.
#[derive(Clone)]
struct BoundTokenizer {
    source: Arc<[u8]>,
    tokenizer: &'static Tokenizer,
}
/// The existing per-Image binding table.
static TOKENIZERS: OnceLock<Mutex<Vec<Option<BoundTokenizer>>>> = OnceLock::new();

fn tokenizers() -> &'static Mutex<Vec<Option<BoundTokenizer>>> {
    TOKENIZERS.get_or_init(|| Mutex::new(Vec::new()))
}
static REQUESTS: Mutex<Vec<Option<Request>>> = Mutex::new(Vec::new());

// The host library keeps its normal OS backend. Only the role staticlib
// provides std's libc entropy call through the same upstream hardware backend.
#[cfg(feature="freestanding")]
mod entropy;

/// # Safety
/// The serialized call borrows `json` for `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn mos_text_init(
    json: *const u8,
    bytes: usize,
    slots: usize,
    binding: usize,
) -> i32 {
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
    mos_text_http_reserve(slots)
}

/// The tokenizer bound to one Image, cloned so a caller holds it across a
/// call without keeping the table locked.
fn tokenizer(binding: usize) -> &'static Tokenizer {
    tokenizers().lock().unwrap()[binding - 1].as_ref().unwrap().tokenizer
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

    let tokenizer = tokenizer(binding);
    let body: serde_json::Value =
        match serde_json::from_slice(std::slice::from_raw_parts(body, bytes)) {
            Ok(value) => value,
            Err(_) => return -1,
        };
    let params = &body["sampling_params"];
    let Some(budget) = params["max_new_tokens"].as_u64()
        .and_then(|n| u32::try_from(n).ok()).filter(|n| *n != 0)
    else { return -1; };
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

        let values = match tokenizer.encode_batch(texts, true) {
            Ok(value) => value,
            Err(_) => return -4,
        };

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

    if encoded.iter().any(|e| e.is_empty()) {
        return -7;
    }
    let words = 4 + encoded.iter().map(|e| 3 + e.len()).sum::<usize>();
    let bytes = words * 4;
    if bytes > capacity || bytes > i32::MAX as usize {
        return -5;
    }
    let mut at = 0;
    let mut write = |word: u32| {
        let raw = word.to_le_bytes();
        std::ptr::copy_nonoverlapping(raw.as_ptr(), output.add(at), raw.len());
        at += raw.len();
    };
    for word in [0x31534f4d, 9, (words as u32 - 4) * 4, encoded.len() as u32] {
        write(word);
    }
    // The owner assigns decoder IDs when it adopts the encoder's wire.
    for encoding in &encoded {
        for word in [0, encoding.len() as u32, budget as u32] {
            write(word);
        }
        for &word in encoding {
            write(word);
        }
    }

    bytes as i32
}

/// Reserve decoder credits for the owner's serving table, from the existing text heap.
#[no_mangle]
pub extern "C" fn mos_text_http_reserve(slots: usize) -> i32 {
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

    let tokenizer = tokenizer(binding);
    let wire = std::slice::from_raw_parts_mut(wire, bytes).as_chunks_mut::<4>().0;
    let count = u32::from_le_bytes(wire[3]) as usize;
    let mut requests = REQUESTS.lock().unwrap();
    let slots: Vec<_> = requests.iter().enumerate()
        .filter_map(|(slot, request)| request.is_none().then_some(slot)).take(count).collect();
    if slots.len() != count {
        return -11; // EAGAIN: no owner table or prepared wire changed.
    }
    let mut at = 4;
    for (index, slot) in slots.into_iter().enumerate() {
        let tokens = u32::from_le_bytes(wire[at + 1]) as usize;
        let budget = u32::from_le_bytes(wire[at + 2]) as usize;
        wire[at] = (slot as u32 + 1).to_le_bytes();
        requests[slot] = Some(Request {
            stream: tokenizer.decode_stream(true), ids: Vec::new(), text: String::new(),
            index, budget, tokenizer,
        });
        at += 3 + tokens;
    }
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

        } else {
            return -6;
        }
    } else if !matches!(op, 17 | 18 | 19) {
        return -6;
    }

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

#[cfg(test)]
mod tests;
