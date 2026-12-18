//! Binding/decoder ownership with the upstream WordLevel fixture, not model
//! arithmetic or a checkpoint qualification. Global FFI state is serialized.
use super::*;
use std::sync::Mutex;
static SERIAL: Mutex<()> = Mutex::new(());
fn input(word: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel","vocab":{"<unk>":0,(word):1},"unk_token":"<unk>"}})).unwrap()
}
fn bind(json: &[u8], binding:usize, slots:usize) {
    assert_eq!(unsafe { mos_text_init(json.as_ptr(), json.len(), slots, binding) }, 0);
}

fn open(binding: usize, prompt: &str, output: u32) -> Vec<u32> {
    let (request, mut wire) = (serde_json::to_vec(&serde_json::json!({"text": prompt, "stream": true, "sampling_params": {"max_new_tokens": output}})).unwrap(), vec![0u32; 256]);
    let bytes = unsafe { mos_text_http_prepare(request.as_ptr(), request.len(), wire.as_mut_ptr().cast(), wire.len() * 4, binding) };
    assert!(bytes > 0);
    wire.truncate(bytes as usize / 4); wire
}

fn published_text(id: u32) -> serde_json::Value {
    let mut output = [0; 512];
    let bytes = unsafe { mos_text_http_event(id, 16, 1, 1, output.as_mut_ptr(), output.len()) }; assert!(bytes > 8);
    serde_json::from_slice(&output[6..bytes as usize - 2]).unwrap()
}

#[test]
fn identical_owned_bytes_share_a_tokenizer_without_truncating_live_slots() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    let mut caller=input("same");
    bind(&caller,1,4);
    for (ids, expected) in [("[1,2]",52), ("[[1],[2]]",80), ("[]",-7),
        ("[[]]",-7), ("[4294967296]",-1), ("[-1]",-1), ("[1.0]",-1), ("[true]",-1)] {
        let body=std::format!("{{\"input_ids\":{ids},\"stream\":true,\"sampling_params\":{{\"max_new_tokens\":1}}}}"); let mut wire=[0u32;64];
        assert_eq!(unsafe { mos_text_http_prepare(body.as_ptr(),body.len(),wire.as_mut_ptr().cast(),wire.len()*4,1) },expected);
        if expected > 0 { let mut at=4; for _ in 0..wire[3] { mos_text_http_drop(wire[at]); at+=7+wire[at+1] as usize; } }
    }
    let (first, held) = (tokenizer(1), unsafe { (&*std::ptr::addr_of!(TOKENIZERS))[0].unwrap() });
    assert_ne!(held.source.as_ptr(),caller.as_ptr());
    caller.fill(0); // The FFI buffer no longer belongs to this component.
    let (id, original) = (open(1, "same", 1)[4], input("same")); bind(&original,2,1);
    assert!(std::ptr::eq(first,tokenizer(2)));
    assert_eq!(held.source,&original[..]);
    assert!(unsafe { (&*std::ptr::addr_of!(REQUESTS))[id as usize - 1].is_some() });
    mos_text_http_drop(id);
}
#[test]
fn a_rebind_cannot_change_an_open_requests_final_vocabulary() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    bind(&input("before"),1,4);
    let old=tokenizer(1);
    let first = open(1, "before", 1)[4]; bind(&input("after"), 1, 4);
    assert!(!std::ptr::eq(old, tokenizer(1)));
    let second = open(1, "after", 1)[4];
    assert_eq!((published_text(first)["text"].clone(), published_text(second)["text"].clone()), ("before".into(), "after".into()));
    mos_text_http_drop(first); mos_text_http_drop(second);
}

#[test]
fn serving_growth_preserves_live_decoders_and_exposes_the_entire_cohort_demand() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    { let requests=unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) }; assert!(requests.iter().all(Option::is_none)); requests.clear(); }
    bind(&input("same"),1,32);
    let bound=tokenizer(1);
    let prompt = std::iter::repeat_n("same", 128).collect::<Vec<_>>().join(" ");
    let mut wires=Vec::new();
    let mut demand=0;
    for index in 0..169 {
        if index==32 {
            assert_eq!(mos_text_http_available(),0);
            assert_eq!(mos_text_http_reserve(289),0);
            assert_eq!(mos_text_http_available(),257);
            let requests=unsafe { &mut *std::ptr::addr_of_mut!(REQUESTS) };
            assert!(requests[..32].iter().all(|r|r.as_ref().is_some_and(|r|std::ptr::eq(r.tokenizer,bound))));
        }
        let wire = open(1, &prompt, 128);
        assert_eq!(wire[4],index+1);
        assert_eq!((wire[5],wire[6]),(128,128));
        demand+=wire[5]+wire[6];
        wires.push(wire);
    }
    assert_eq!(demand,43264);
    assert_eq!(mos_text_http_available(),289-169);
    assert_eq!((mos_text_http_reserve(32), mos_text_http_reserve(0), mos_text_http_reserve(usize::MAX)), (0, 0, -11)); // Never shrink another owner's IDs.
    assert_eq!(mos_text_http_available(),289-169);
    // Old slots decode through their exact retained tokenizer after growth.
    let mut output=[0u8;1024];
    for index in [0,128,168] { assert!(unsafe{mos_text_http_event(wires[index][4],16,1,1,output.as_mut_ptr(),output.len())}>0); }
    for wire in wires {mos_text_http_drop(wire[4]);}
    assert_eq!(mos_text_http_available(),289);
}

#[test]
fn cumulative_frames_report_actual_size_and_retries_keep_one_publication() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    bind(&input("same"), 1, 4);
    let (id, mut output, mut grew) = (open(1, "same", 1148)[4], Vec::new(), false);
    for sequence in 1..=1148 {
        let mut bytes = unsafe { mos_text_http_event(id, 16, sequence, 1, output.as_mut_ptr(), output.len()) };
        assert!(bytes > 0);
        while bytes as usize > output.len() {
            grew = true;
            output.resize(bytes as usize, 0);
            bytes = unsafe { mos_text_http_event(id, 18, sequence, 1, output.as_mut_ptr(), output.len()) };
            // Retry after a physical allocation refusal also names the same
            // engine sequence; even the token op must not append it twice.
            assert_eq!(unsafe { mos_text_http_event(id, 16, sequence, 1, output.as_mut_ptr(), output.len()) }, bytes);
        }
        let row: serde_json::Value = serde_json::from_slice(&output[6..bytes as usize - 2]).unwrap();
        assert_eq!((&row["meta_info"]["completion_tokens"], row["output_ids"].as_array().unwrap().len()), (&serde_json::json!(sequence), sequence as usize));
        assert_eq!(row["meta_info"]["finish_reason"].is_null(), sequence != 1148);
    }
    assert!(grew);
    mos_text_http_drop(id);
}

#[test]
fn final_token_decodes_complete_utf8_and_render_retries_keep_length_or_abort() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut json: serde_json::Value = serde_json::from_slice(&input("Ã")).unwrap();
    json["model"]["vocab"] = serde_json::json!({"<unk>":0,"Ã":1,"©":2});
    json["decoder"] = serde_json::json!({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true});
    bind(&serde_json::to_vec(&json).unwrap(), 1, 4);
    for (budget, expected) in [(1, "�"), (2, "é")] {
        let id = open(1, "Ã", budget)[4];
        let mut out = [0u8; 512];
        for sequence in 1..budget {
            let n = unsafe { mos_text_http_event(id, 16, sequence, sequence, out.as_mut_ptr(), out.len()) }; assert!(serde_json::from_slice::<serde_json::Value>(&out[6..n as usize - 2]).unwrap()["meta_info"]["finish_reason"].is_null());
        }
        let required = unsafe { mos_text_http_event(id, 16, budget, budget, out.as_mut_ptr(), 1) }; assert!(required > 1);
        for op in [18, 16] {
            let n = unsafe { mos_text_http_event(id, op, budget, budget, out.as_mut_ptr(), out.len()) }; assert!(n > required);
            let row: serde_json::Value = serde_json::from_slice(&out[6..n as usize - 2]).unwrap();
            assert_eq!((&row["text"], row["output_ids"].as_array().unwrap().len()), (&serde_json::json!(expected), budget as usize));
            assert_eq!(row["meta_info"]["finish_reason"], serde_json::json!({"length":budget,"type":"length"}));
        }
        mos_text_http_drop(id);
    }
    let (id, mut out) = (open(1, "Ã", 2)[4], [0u8; 512]);
    for op in [17, 19] {
        let n = unsafe { mos_text_http_event(id, op, 0, 1, out.as_mut_ptr(), out.len()) };
        let row: serde_json::Value = serde_json::from_slice(&out[6..n as usize - 2]).unwrap();
        assert_eq!((&row["output_ids"], &row["meta_info"]["finish_reason"]), (&serde_json::json!([]), &serde_json::json!({"type":"abort"})));
    }
    mos_text_http_drop(id);
}

#[test]
fn api_streams_json_stops_and_parameter_refusals_share_decoder_ownership() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut json: serde_json::Value = serde_json::from_slice(&input("same")).unwrap();
    json["model"]["vocab"] = serde_json::json!({"<unk>":0,"same":1,"<|im_start|>":2,"prefix same":3});
    bind(&serde_json::to_vec(&json).unwrap(), 1, 4);
    let prepare = |body: serde_json::Value| {
        let body = serde_json::to_vec(&body).unwrap(); let mut wire = [0u32; 256];
        let bytes = unsafe { mos_text_http_prepare(body.as_ptr(), body.len(), wire.as_mut_ptr().cast(), wire.len()*4, 1) };
        (bytes, wire)
    };
    for chat in [false, true] { for streaming in [false, true] {
        let mut body = serde_json::json!({"model":"fixture","stream":streaming,"max_tokens":null,"max_completion_tokens":2,"n":1,"response_format":{"type":"text"},"user":"client","seed":7,"logit_bias":if streaming { serde_json::Value::Null } else { serde_json::json!({}) },"stop":["absent","界".repeat(4096)],"stream_options":{"include_usage":true}});
        if chat { body["messages"] = serde_json::json!([{"role":"developer","content":[{"type":"text","text":"sa"},{"type":"text","text":"me"}]},{"role":"assistant","content":null},{"role":"user","content":"","tool_calls":null,"function_call":null}]); body["logprobs"] = false.into(); body["tool_choice"] = "none".into(); if streaming { body["tools"] = serde_json::json!([]); } }
        else { body["prompt"] = if streaming { serde_json::json!(["same"]) } else { "same".into() }; }
        let (n, wire) = prepare(body.clone()); assert!(n > 0); let (id, mut out) = (wire[4], [0u8; 2048]);
        for sequence in 1..=2 {
            let n = unsafe { mos_text_http_event(id, 16, sequence, 1, out.as_mut_ptr(), 1) };
            if !streaming && sequence == 1 { assert_eq!(n, 0); continue; }
            assert!(n > 1);
            let n = unsafe { mos_text_http_event(id, 18, sequence, 1, out.as_mut_ptr(), out.len()) } as usize;
            let frame = if streaming { out[..n].split(|b| *b == b'\n').next().unwrap().strip_prefix(b"data: ").unwrap() } else { &out[..n] };
            let data: serde_json::Value = serde_json::from_slice(frame).unwrap();
            assert_eq!(data["choices"][0]["finish_reason"], if sequence == 2 { serde_json::json!("length") } else { serde_json::Value::Null });
            if streaming && sequence == 2 { assert!(std::str::from_utf8(&out[..n]).unwrap().contains("\"choices\":[]")); }
            if !streaming { assert_eq!(data["usage"]["completion_tokens"], 2); }
            let saved = out[..n].to_vec(); assert_eq!(unsafe { mos_text_http_event(id, 16, sequence, 1, out.as_mut_ptr(), out.len()) }, n as i32); assert_eq!(&out[..n], saved);
        }
        mos_text_http_drop(id);
        for (key, value) in [("temperature", serde_json::json!(-0.5)), ("top_p", serde_json::json!(0.0)), ("top_p", serde_json::json!(1.5)), ("stream", serde_json::json!(1)),
            ("logit_bias", serde_json::json!({"1":-100})), ("logit_bias", serde_json::json!({"1":100})), ("logit_bias", serde_json::json!([])), ("logit_bias", serde_json::json!("invalid")), ("tools", serde_json::json!([{"type":"function","function":{}}])), ("tools", serde_json::json!("invalid")), ("tool_choice", serde_json::json!("auto")), ("messages", serde_json::json!([{"role":"user","content":"same","tool_calls":[]}])),
            ("messages", serde_json::json!([{"role":"assistant","content":"same","function_call":{"name":"lookup","arguments":"{}"}}])), ("messages", serde_json::json!([{"role":"user","content":[{"type":"image_url","image_url":{}}]}])), ("messages", serde_json::json!([{"role":"user","content":null}])), ("max_completion_tokens", serde_json::json!(0)), ("stop", serde_json::json!([""])), ("n", serde_json::json!(2)), ("response_format", serde_json::json!({"type":"json_object"})), ("seed", serde_json::json!(1.5)), ("user", serde_json::json!(42)), ("stop", serde_json::json!([]))] {
            let mut invalid = body.clone(); invalid[key] = value; assert_eq!(prepare(invalid).0, -1, "{key}");
        }
    }}
    let (_, wire) = prepare(serde_json::json!({"model":"fixture","prompt":"same","stream":true,"max_tokens":8,"stop":"same same"}));
    let (id, mut out)=(wire[4], [0u8;2048]);
    let n=unsafe {mos_text_http_event(id,16,1,3,out.as_mut_ptr(),out.len())};
    assert!(n>0); let text=std::str::from_utf8(&out[..n as usize]).unwrap(); assert!(text.contains("prefix ") && !text.contains("same"));
    assert_eq!(unsafe {(mos_text_http_event(id,16,2,1,out.as_mut_ptr(),out.len()), mos_text_http_event(id,20,0,0,out.as_mut_ptr(),out.len()))},(0,1));
    let n=unsafe {mos_text_http_event(id,17,2,1,out.as_mut_ptr(),out.len())};
    let row:serde_json::Value=serde_json::from_slice(&out[6..n as usize-2]).unwrap();
    assert_eq!(row["choices"][0]["finish_reason"],"stop"); assert_eq!(row["choices"][0]["text"],""); assert_eq!(unsafe { (&*std::ptr::addr_of!(REQUESTS))[id as usize-1].as_ref().unwrap().text.as_str() },"prefix ");
    mos_text_http_drop(id); let (_, wire) = prepare(serde_json::json!({"model":"fixture","prompt":"same","max_tokens":8}));
    let n=unsafe {mos_text_http_event(wire[4],22,1,1,out.as_mut_ptr(),out.len())};
    let row:serde_json::Value=serde_json::from_slice(&out[..n as usize]).unwrap();
    assert_eq!(row["choices"][0]["finish_reason"],"length"); assert_eq!(row["usage"]["completion_tokens"],1);
    mos_text_http_drop(wire[4]);
}
#[test]
fn thinking_splits_reasoning_from_answer_without_leaking_tag_fragments() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut json: serde_json::Value = serde_json::from_slice(&input("same")).unwrap();
    json["model"]["vocab"] = serde_json::json!({"<unk>":0,"same":1,"<|im_start|>":2,"</":3,"think>":4,"</think>":5});
    json["decoder"] = serde_json::json!({"type":"Fuse"});
    bind(&serde_json::to_vec(&json).unwrap(), 1, 4);
    for streaming in [false, true] {
        let body = serde_json::to_vec(&serde_json::json!({"model":"m","stream":streaming,"messages":[{"role":"user","content":"same"}],if streaming { "enable_thinking" } else { "chat_template_kwargs" }:if streaming { serde_json::json!(true) } else { serde_json::json!({"enable_thinking":true}) }})).unwrap();
        let mut wire = [0u32; 64];
        assert!(unsafe { mos_text_http_prepare(body.as_ptr(), body.len(), wire.as_mut_ptr().cast(), 256, 1) } > 0); assert_eq!(wire[6], 4096);
        let (mut reasoning, mut answer, mut out) = (String::new(), String::new(), [0u8; 1024]);
        for (sequence, (op, token)) in [(16, 1), (16, 3), (16, 4), (16, 1), (17, 1)].into_iter().enumerate() {
            let n = unsafe { mos_text_http_event(wire[4], op, sequence as u32 + 1, token, out.as_mut_ptr(), out.len()) } as usize;
            if n == 0 { continue; }
            let data: serde_json::Value = serde_json::from_slice(if streaming { &out[6..n - 2] } else { &out[..n] }).unwrap();
            let c = &data["choices"][0][if streaming { "delta" } else { "message" }];
            reasoning += c["reasoning_content"].as_str().unwrap();
            answer += c["content"].as_str().unwrap();
        }
        assert_eq!((reasoning.as_str(), answer.as_str()), ("same", "same"), "{streaming}");
        mos_text_http_drop(wire[4]);
    }
}
#[test]
fn tool_calls_stream_and_complete_without_leaking_markup() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut json: serde_json::Value = serde_json::from_slice(&input("same")).unwrap();
    json["model"]["vocab"] = serde_json::json!({"<unk>":0,"same":1,"<|im_start|>":2,"<tool_call>":3,"{\"name\":\"f\",\"arguments\":{\"a\":1}}":4,"</tool_call>":5});
    json["decoder"] = serde_json::json!({"type":"Fuse"});
    bind(&serde_json::to_vec(&json).unwrap(), 1, 4);
    for streaming in [false, true] {
        let body = serde_json::to_vec(&serde_json::json!({"model":"m","stream":streaming,"tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"user","content":"same"},
            {"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"same"}]})).unwrap();
        let (mut wire, mut out, mut content, mut calls, mut finish) = ([0u32; 256], [0u8; 1024], String::new(), Vec::new(), serde_json::Value::Null);
        assert!(unsafe { mos_text_http_prepare(body.as_ptr(), body.len(), wire.as_mut_ptr().cast(), 1024, 1) } > 0);
        for (sequence, token) in [1, 3, 4, 5, 0].into_iter().enumerate() {
            let n = unsafe { mos_text_http_event(wire[4], if token == 0 { 17 } else { 16 }, sequence as u32 + 1, token, out.as_mut_ptr(), out.len()) } as usize;
            if n == 0 { continue; }
            let data: serde_json::Value = serde_json::from_slice(if streaming { &out[6..n - 2] } else { &out[..n] }).unwrap();
            let c = &data["choices"][0][if streaming { "delta" } else { "message" }];
            (content, finish) = (content + c["content"].as_str().unwrap(), data["choices"][0]["finish_reason"].clone());
            calls.extend(c["tool_calls"].as_array().cloned().unwrap_or_default());
        }
        assert_eq!((content.as_str(), finish.as_str(), calls.len()), ("same", Some("tool_calls"), 1), "{streaming}");
        assert_eq!(calls[0]["function"], serde_json::json!({"name":"f","arguments":"{\"a\":1}"}));
        mos_text_http_drop(wire[4]);
    }
}
