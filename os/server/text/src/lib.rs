//! Native entrypoints for the same Hugging Face tokenizer used by SGLang.
//! The host serializes calls; no tokenizer algorithm or vocabulary is authored.
use serde::Serialize;
use std::io::{Cursor, Write};
use tokenizers::{
    decoders::DecoderWrapper, models::ModelWrapper, normalizers::NormalizerWrapper,
    pre_tokenizers::PreTokenizerWrapper, processors::PostProcessorWrapper, tokenizer::DecodeStream,
    Tokenizer,
};

struct Request {
    stream: DecodeStream<'static, ModelWrapper, NormalizerWrapper, PreTokenizerWrapper,
                         PostProcessorWrapper, DecoderWrapper>,
    ids: Vec<u32>,
    text: String,
    index: usize,
    budget: usize,
    api: Option<Api>,
    /// Exact immutable tokenizer borrowed by this stream. A later Image
    /// rebind cannot change the vocabulary used to finish this Request.
    tokenizer: &'static Tokenizer,
}
struct Api {
    id: u64,
    chat: bool,
    streaming: bool,
    model: String,
    prompt_tokens: usize,
    stops: Vec<String>,
    stopped: bool,
    emitted: usize,
    frame_start: usize,
    include_usage: bool,
    thinking: bool,
    tools: bool,
}
/// One owned immutable input and the upstream tokenizer it produced.
#[derive(Clone, Copy)]
struct BoundTokenizer {
    source: &'static [u8],
    tokenizer: &'static Tokenizer,
}
// The host serializes all entry points; no table borrow survives a call.
static mut TOKENIZERS: Vec<Option<BoundTokenizer>> = Vec::new();
static mut REQUESTS: Vec<Option<Request>> = Vec::new();
static mut NEXT_COMPLETION: u64 = 1;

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
    if json.is_null() || binding == 0 {
        return -1;
    }
    tokenizers::utils::parallelism::set_parallelism(false);
    let input = std::slice::from_raw_parts(json, bytes);
    let table = unsafe { &mut *std::ptr::addr_of_mut!(TOKENIZERS) };
    let shared = table.iter().flatten().find(|bound| bound.source == input).copied();
    let bound = match shared {
        Some(bound) => bound,
        None => {
            let tokenizer = match Tokenizer::from_bytes(input) {
                Ok(value) => value,
                Err(_) => return -1,
            };
            BoundTokenizer {
                source: Box::leak(input.into()),
                tokenizer: Box::leak(Box::new(tokenizer)),
            }
        }
    };
    if table.len() < binding {
        table.resize_with(binding, || None);
    }
    table[binding - 1] = Some(bound);
    mos_text_http_reserve(slots)
}

/// The tokenizer bound to one Image.
fn tokenizer(binding: usize) -> &'static Tokenizer {
    unsafe { (&*std::ptr::addr_of!(TOKENIZERS))[binding - 1].as_ref().unwrap().tokenizer }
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
    let mut body: serde_json::Value =
        match serde_json::from_slice(std::slice::from_raw_parts(body, bytes)) {
            Ok(value) => value,
            Err(_) => return -1,
        };
    let api = body.get("prompt").is_some() || body.get("messages").is_some();
    let params = if api { &body } else { &body["sampling_params"] };
    let default = serde_json::Value::from(4096);
    let budget = if api {
        params.get("max_completion_tokens").filter(|v| !v.is_null())
            .or_else(|| params.get("max_tokens").filter(|v| !v.is_null())).unwrap_or(&default)
    } else { &params["max_new_tokens"] };
    let Some(budget) = budget.as_u64()
        .and_then(|n| u32::try_from(n).ok()).filter(|n| *n != 0)
    else { return -1; };
    // Omitted or null `temperature`/`top_p`/`seed` mean greedy, 1.0 and 0 (time-seeded).
    let number = |key: &str, default: f64| match params.get(key) {
        None | Some(serde_json::Value::Null) => Some(default),
        Some(v) => v.as_f64().filter(|n| n.is_finite()),
    };
    let (Some(temperature), Some(top_p)) = (number("temperature", 0.0), number("top_p", 1.0)) else { return -1; };
    let seed = match params.get("seed") {
        None | Some(serde_json::Value::Null) => Some(0),
        Some(v) => v.as_i64().map(|n| n as u64).or_else(|| v.as_u64()),
    };
    let Some(seed) = seed else { return -1; };
    if temperature < 0.0 || top_p <= 0.0 || top_p > 1.0 || (!api && body["stream"] != true) { return -1; }
    let sampling = [(temperature as f32).to_bits(), (top_p as f32).to_bits(), seed as u32, (seed >> 32) as u32];
    let mut config = None;
    if api {
        let Some(model) = body["model"].as_str().filter(|s| !s.is_empty()) else { return -1; };
        let streaming = match body.get("stream") {
            None | Some(serde_json::Value::Null) => false,
            Some(v) => match v.as_bool() { Some(v) => v, None => return -1 },
        };
        if body.get("n").is_some_and(|v| !v.is_null() && v.as_u64() != Some(1))
            || ["functions", "function_call", "best_of", "suffix"]
                .iter().any(|k| body.get(*k).is_some_and(|v| !v.is_null()))
            || ["frequency_penalty", "presence_penalty"].iter().any(|k| body.get(*k).is_some_and(|v| !v.is_null() && v.as_f64() != Some(0.0)))
            || body.get("logit_bias").is_some_and(|v| !v.is_null() && v.as_object().is_none_or(|bias| !bias.is_empty()))
            || body.get("response_format").is_some_and(|v| !v.is_null() && v["type"] != "text")
            || body.get("echo").is_some_and(|v| !v.is_null() && v != false)
            || body.get("logprobs").is_some_and(|v| !v.is_null() && !(body.get("messages").is_some() && v == false))
            || body.get("user").is_some_and(|v| !v.is_null() && !v.is_string())
        { return -1; }
        let stops = match body.get("stop") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
            Some(v) => match serde_json::from_value::<Vec<String>>(v.clone()) {
                Ok(v) if (1..=4).contains(&v.len()) && v.iter().all(|s| !s.is_empty()) => v,
                _ => return -1,
            },
        };
        let include_usage = match body.get("stream_options") {
            None | Some(serde_json::Value::Null) => false,
            Some(v) if v.is_object() => match v.get("include_usage") {
                None | Some(serde_json::Value::Null) => false,
                Some(v) => match v.as_bool() { Some(v) => v, None => return -1 },
            },
            _ => return -1,
        };
        let chat = body.get("messages").is_some();
        // `chat_template_kwargs` takes precedence over the top-level flag, so an explicit false wins.
        let flag = |k: &str| body["chat_template_kwargs"][k].as_bool().or(body[k].as_bool()) == Some(true);
        let present = |k: &str| body.get(k).is_some_and(|v| !v.is_null());
        let mut declared = String::new();
        if present("tools") || present("tool_choice") {
            if !chat { return -1; }
            let named = |t: &serde_json::Value| t["type"] == "function" && t["function"]["name"].as_str().is_some_and(|n| !n.is_empty());
            let tools = body["tools"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let choice = &body["tool_choice"];
            if !tools.iter().all(named)
                || !(choice.is_null() || choice.as_str().is_some_and(|c| ["auto", "none", "required"].contains(&c))
                    || (named(choice) && tools.iter().any(|t| t["function"]["name"] == choice["function"]["name"])))
                || (present("tool_choice") && tools.is_empty() && choice != "none")
                || (present("tools") && !body["tools"].is_array())
            { return -1; }
            if choice != "none" && !tools.is_empty() {
                declared = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>".into();
                for tool in tools { declared += &format!("\n{tool}"); }
                declared += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
            }
        }
        config = Some(Api { tools: !declared.is_empty(), id: 0, chat, streaming, model: model.into(),
            prompt_tokens: 0, stops, stopped: false, emitted: 0, frame_start: 0, include_usage,
            thinking: flag("enable_thinking") });
        let prompt = if let Some(messages) = body.get("messages") {
            // All currently served Qwen Images use the same ChatML transcript.
            if tokenizer.token_to_id("<|im_start|>").is_none() { return -1; }
            let Some(messages) = messages.as_array().filter(|v| !v.is_empty()) else { return -1; };
            let mut prompt = String::new();
            if !declared.is_empty() && !matches!(messages[0]["role"].as_str(), Some("system" | "developer")) {
                prompt = format!("<|im_start|>system\n{declared}<|im_end|>\n");
            }
            let mut tool_turn = false;
            for (turn, message) in messages.iter().enumerate() {
                if message.get("function_call").is_some_and(|v| !v.is_null()) { return -1; }
                let Some(role @ ("system" | "developer" | "user" | "assistant" | "tool")) = message["role"].as_str() else { return -1; };
                if role != "tool" && tool_turn { prompt.push_str("<|im_end|>\n"); tool_turn = false; }
                let content = match &message["content"] {
                    serde_json::Value::String(s) => s.clone(),
                    serde_json::Value::Null if role == "assistant" => String::new(),
                    serde_json::Value::Array(parts) => {
                        let mut text = String::new();
                        for part in parts {
                            let (Some("text"), Some(t)) = (part["type"].as_str(), part["text"].as_str()) else { return -1; };
                            text.push_str(t);
                        }
                        text
                    }
                    _ => return -1,
                };
                if role == "tool" {
                    if !tool_turn { prompt.push_str("<|im_start|>user"); tool_turn = true; }
                    prompt += &format!("\n<tool_response>\n{content}\n</tool_response>");
                    continue;
                }
                let mut content = content;
                if let (true, "assistant", Some(r)) = (flag("preserve_thinking"), role, message["reasoning_content"].as_str().filter(|r| !r.is_empty())) {
                    content = format!("<think>\n{r}\n</think>\n\n{content}");
                }
                if turn == 0 && !declared.is_empty() && matches!(role, "system" | "developer") { content = if content.is_empty() { declared.clone() } else { format!("{content}\n\n{declared}") }; }
                prompt += &format!("<|im_start|>{}\n{content}", if role == "developer" { "system" } else { role });
                let calls = match &message["tool_calls"] {
                    serde_json::Value::Null => &[][..],
                    serde_json::Value::Array(calls) if role == "assistant" => calls,
                    _ => return -1,
                };
                for (n, call) in calls.iter().enumerate() {
                    let (Some(name), arguments) = (call["function"]["name"].as_str(), &call["function"]["arguments"]) else { return -1; };
                    let arguments = match arguments { serde_json::Value::String(s) => s.clone(), serde_json::Value::Object(_) => arguments.to_string(), _ => return -1 };
                    if n > 0 || !content.is_empty() { prompt.push('\n'); }
                    prompt += &format!("<tool_call>\n{{\"name\": {}, \"arguments\": {arguments}}}\n</tool_call>", serde_json::Value::from(name));
                }
                prompt.push_str("<|im_end|>\n");
            }
            if tool_turn { prompt.push_str("<|im_end|>\n"); }
            prompt.push_str(if config.as_ref().is_some_and(|api| api.thinking) { "<|im_start|>assistant\n<think>\n" }
                else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" });
            prompt
        } else {
            // A one-element list is the same prompt, as batching clients send it.
            let one = body["prompt"].as_array().filter(|v| v.len() == 1).map(|v| &v[0]);
            let Some(prompt) = one.unwrap_or(&body["prompt"]).as_str().filter(|s| !s.is_empty()) else { return -1; };
            prompt.into()
        };
        body["text"] = prompt.into();
    }
    let (encodings, ids) = if !body["text"].is_null() {
        let texts = match body["text"].take() {
            serde_json::Value::String(value) => vec![value],
            value => match serde_json::from_value::<Vec<String>>(value) {
                Ok(values) => values,
                Err(_) => return -1,
            },
        };
        if texts.is_empty() {
            return -7;
        }

        match tokenizer.encode_batch(texts, true) {
            Ok(value) => (value, Vec::new()),
            Err(_) => return -4,
        }
    } else {
        // The existing asynchronous ownership check uses worker-qualified IDs.
        // Timed service requests always use text and the branch above.
        let ids = body["input_ids"].take();
        let single = ids.as_array().and_then(|rows| rows.first())
            .is_some_and(serde_json::Value::is_number);
        let rows = if single {
            serde_json::from_value::<Vec<u32>>(ids).map(|row| vec![row])
        } else {
            serde_json::from_value::<Vec<Vec<u32>>>(ids)
        };
        match rows {
            Ok(rows) if rows.is_empty() => return -7,
            Ok(rows) => (Vec::new(), rows),
            Err(_) => return -1,
        }
    };

    let encoded = encodings.iter().map(|value| value.get_ids()).chain(ids.iter().map(Vec::as_slice));
    if encoded.clone().any(|e| e.is_empty()) || encodings.len() + ids.len() > 128 {
        return -7;
    }
    let words = 4 + encoded.clone().map(|e| 7 + e.len()).sum::<usize>();
    let bytes = words * 4;
    if bytes > capacity || bytes > i32::MAX as usize {
        return -5;
    }
    let requests = unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) };
    let count = encodings.len() + ids.len();
    if requests.iter().filter(|r| r.is_none()).take(count).count() != count { return -11; }
    let mut slots = requests.iter_mut().enumerate().filter(|(_, r)| r.is_none());
    let mut at = 0;
    let mut write = |word: u32| {
        let raw = word.to_le_bytes();
        std::ptr::copy_nonoverlapping(raw.as_ptr(), output.add(at), raw.len());
        at += raw.len();
    };
    for word in [0x31534f4d, 10, (words as u32 - 4) * 4, (encodings.len() + ids.len()) as u32] {
        write(word);
    }
    // Encode and adopt in this serialized call; no second table or prepared config survives it.
    for (index, encoding) in encoded.enumerate() {
        let (slot, request) = slots.next().unwrap();
        let mut api = config.take();
        if let Some(api) = &mut api {
            api.prompt_tokens = encoding.len();
            api.id = NEXT_COMPLETION;
            NEXT_COMPLETION += 1;
        }
        *request = Some(Request { stream: tokenizer.decode_stream(true), ids: Vec::new(),
            text: String::new(), index, budget: budget as usize, api, tokenizer });
        for word in [slot as u32 + 1, encoding.len() as u32, budget as u32].into_iter().chain(sampling) {
            write(word);
        }
        for &word in encoding {
            write(word);
        }
    }

    bytes as i32
}

/// Complete `<tool_call>{"name":..,"arguments":..}</tool_call>` blocks as OpenAI tool calls.
fn tool_calls(text: &str, completion: u64) -> Vec<serde_json::Value> {
    let blocks = text.split("<tool_call>").skip(1).filter_map(|b| b.split_once("</tool_call>"));
    let parsed = blocks.filter_map(|(call, _)| serde_json::from_str::<serde_json::Value>(call.trim()).ok());
    parsed.filter_map(|call| {
        let name = call["name"].as_str()?;
        let arguments = match &call["arguments"] { serde_json::Value::String(s) => s.clone(), serde_json::Value::Null => "{}".into(), v => v.to_string() };
        Some((name.to_string(), arguments))
    }).enumerate().map(|(index, (name, arguments))| serde_json::json!({"index":index,"id":format!("call_{completion}_{index}"),
        "type":"function","function":{"name":name,"arguments":arguments}})).collect()
}

/// Reserve decoder credits for the owner's serving table, from the existing text heap.
#[no_mangle]
pub extern "C" fn mos_text_http_reserve(slots: usize) -> i32 {
    let requests = unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) };
    let additional = slots.saturating_sub(requests.len());
    if requests.try_reserve_exact(additional).is_err() { return -11; }
    if additional != 0 { requests.resize_with(slots, || None); }
    0
}

/// Decoder credits belong to this text Model. Reading them does not adopt IDs
/// or retain an encoder mailbox while another Model may need that CPU port.
#[no_mangle]
pub extern "C" fn mos_text_http_available() -> usize {
    unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) }.iter().filter(|entry| entry.is_none()).count()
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

/// Counts above capacity request buffer growth, not copied bytes. Op 16
/// consumes a token and finishes at the budget; 17 aborts without a token.
/// Ops 18/19 retry rendering; 20 queries a matched stop; 22 marks the engine's final token.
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
    let requests = unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) };
    let request = match requests.get_mut(slot).and_then(Option::as_mut) {
        Some(value) => value,
        None => return -7,
    };
    if op == 20 { return i32::from(request.api.as_ref().is_some_and(|api| api.stopped)); }
    if op == 22 { request.budget = sequence as usize; }
    if matches!(op, 16 | 22) && !request.api.as_ref().is_some_and(|api| api.stopped) {
        let sequence = sequence as usize;
        if sequence == request.ids.len() && request.ids.last() == Some(&value) {
            // Same publication retried after an allocation/framing refusal.
        } else if sequence == request.ids.len() + 1 && request.ids.len() < request.budget {

            if let Some(api) = &mut request.api { api.frame_start = api.emitted; }
            request.ids.push(value);
            if request.ids.len() == request.budget {
                request.text = match request.tokenizer.decode(&request.ids, true) {
                    Ok(value) => value,
                    Err(_) => return -6,
                };
            } else {
                match request.stream.step(value) {
                    Ok(Some(chunk)) => request.text.push_str(&chunk),
                    Ok(None) => (),
                    Err(_) => return -6,
                }
            }

        } else {
            return -6;
        }
    } else if !matches!(op, 16 | 17 | 18 | 19 | 22) {
        return -6;
    }

    let aborted = matches!(op, 17 | 19);
    if op == 17 { if let Some(api) = &mut request.api { api.frame_start = api.emitted; } }
    let mut writer = Cursor::new(std::slice::from_raw_parts_mut(output, capacity));
    let rendered = if let Some(api) = &mut request.api {
        if matches!(op, 16 | 22) && !api.stopped {
            // Emitted text cannot start a future stop; partial prefixes stay withheld.
            let stop = request.text.get(api.emitted..).and_then(|pending|
                api.stops.iter().filter_map(|s| pending.find(s)).min())
                .map(|at| api.emitted + at);
            let eos = ["<|im_end|>", "<|endoftext|>"].iter()
                .any(|s| request.tokenizer.token_to_id(s) == Some(value));
            if let Some(at) = stop { request.text.truncate(at); }
            api.stopped = stop.is_some() || eos;
        }
        let terminal = aborted || request.ids.len() == request.budget;
        if (api.stopped && !terminal) || (!api.streaming && !terminal) { return 0; }
        let finish = if api.stopped || aborted { Some("stop") }
            else if terminal { Some("length") } else { None };
        // Hold a possible stop prefix until the next token, so split stops never leak.
        let (tag, tag_end) = match api.thinking.then(|| request.text.find("</think>")).flatten() {
            Some(at) => (at, at + 8),
            None if api.thinking => (usize::MAX, usize::MAX),
            None => (usize::MAX, 0),
        };
        // Tool calls start at the first opening tag of the answer and never reach `content`.
        let call_at = if api.tools { request.text.get(tag_end..).and_then(|t| t.find("<tool_call>")).map(|at| tag_end + at) } else { None };
        let shown = call_at.unwrap_or(request.text.len());
        let mut end = shown;
        if !terminal {
            let pending = request.text.len().saturating_sub(api.emitted);
            let think = (api.thinking && !request.text.contains("</think>")).then_some("</think>");
            let held = api.stops.iter().map(String::as_str).chain(think).chain(api.tools.then_some("<tool_call>")).flat_map(|s| s.char_indices().skip(1).take_while(|(n, _)| *n <= pending).map(move |(n, _)| &s[..n]))
                .filter(|prefix| request.text[..shown].ends_with(prefix)).map(str::len).max().unwrap_or(0);
            end -= held;
        }
        let Some(delta) = request.text.get(api.frame_start.min(end)..end) else { return -6; };
        // Thinking splits at the closing tag: before it is reasoning, after it is the answer.
        let part = |from: usize, lo: usize, hi: usize, to: usize| request.text.get(from.max(lo)..to.min(hi)).unwrap_or("");
        let start = api.frame_start.min(end);
        let (reasoning, answer) = (part(start, 0, tag, end), part(start, tag_end, usize::MAX, end));
        let whole = (part(0, 0, tag, shown), part(0, tag_end, usize::MAX, shown));
        let choice = if api.chat {
            let mut choice = if api.streaming { serde_json::json!({"index":0,"delta":{"role":"assistant","content":delta},"finish_reason":finish}) }
            else { serde_json::json!({"index":0,"message":{"role":"assistant","content":&request.text[..shown]},"finish_reason":finish,"logprobs":null}) };
            if api.thinking {
                let (reasoning, answer) = if api.streaming { (reasoning, answer) } else { whole };
                let message = &mut choice[if api.streaming { "delta" } else { "message" }];
                message["reasoning_content"] = reasoning.into();
                message["content"] = answer.into();
            }
            let calls = if terminal && api.tools { tool_calls(&request.text[shown..], api.id) } else { Vec::new() };
            if !calls.is_empty() {
                choice[if api.streaming { "delta" } else { "message" }]["tool_calls"] = calls.into();
                if finish == Some("stop") { choice["finish_reason"] = "tool_calls".into(); }
            }
            choice
        } else { serde_json::json!({"index":0,"text":if api.streaming { delta } else { &request.text },"finish_reason":finish,"logprobs":null}) };
        let usage = || serde_json::json!({"prompt_tokens":api.prompt_tokens,"completion_tokens":request.ids.len(),
            "total_tokens":api.prompt_tokens + request.ids.len()});
        let mut data = serde_json::json!({"id":format!("{}-{}", if api.chat { "chatcmpl" } else { "cmpl" }, api.id),"object":if api.chat {
            if api.streaming { "chat.completion.chunk" } else { "chat.completion" }
        } else { "text_completion" },"created":0,"model":api.model,"choices":[choice]});
        if !api.streaming { data["usage"] = usage(); }
        else if api.include_usage { data["usage"] = serde_json::Value::Null; }
        let result = (|| -> std::io::Result<()> {
            if api.streaming { writer.write_all(b"data: ")?; }
            serde_json::to_writer(&mut writer, &data)?;
            if api.streaming {
                writer.write_all(b"\n\n")?;
                if terminal && api.include_usage {
                    data["choices"] = serde_json::json!([]);
                    data["usage"] = usage();
                    writer.write_all(b"data: ")?;
                    serde_json::to_writer(&mut writer, &data)?;
                    writer.write_all(b"\n\n")?;
                }
            }
            Ok(())
        })();
        if result.is_ok() { api.emitted = end; }
        result
    } else {
    let finish_reason = if aborted || request.ids.len() == request.budget {
        Some(SseFinish {
            length: (!aborted).then_some(request.ids.len()),
            kind: if aborted { "abort" } else { "length" },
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
        (|| -> std::io::Result<()> {
            writer.write_all(b"data: ")?;
            serde_json::to_writer(&mut writer, &data)?;
            writer.write_all(b"\n\n")
        })()
    };
    if rendered.is_err() {
        return i32::try_from(capacity.saturating_mul(2).saturating_add(1)).unwrap_or(-5);
    }
    // The HTTP owner still has to publish this terminal event and run cleanup.
    writer.position() as i32
}
/// `mos_text_http_drop`: release the decoder `id` (one-based) names, so the
/// slot can be credited to a later request.
#[no_mangle]
pub extern "C" fn mos_text_http_drop(id: u32) {
    if let Some(slot) = id.checked_sub(1) {
        if let Some(value) = unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) }.get_mut(slot as usize) {
            *value = None;
        }
    }
}

#[cfg(test)]
mod tests;
