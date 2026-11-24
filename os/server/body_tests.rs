// SPDX-License-Identifier: MIT
//! Bodies: decoding what follows an HTTP head.
extern crate std;

use super::*;
use std::vec;
use std::vec::Vec;

/// A fresh parse buffer per call, so a test never anchors a lifetime.
fn buffers() -> [Request<'static>; MAX_REQUESTS] {
    const EMPTY: Request<'static> = Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    };
    [EMPTY; MAX_REQUESTS]
}

/// Build a body the way the tokenizer side writes one.
fn body(requests: &[(u32, u32, &[u32])]) -> Vec<u8> {
    let mut words: Vec<u32> = vec![0, VERSION, 0, requests.len() as u32];
    for &(id, budget, prompt) in requests {
        words.push(id);
        words.push(prompt.len() as u32);
        words.push(budget);
        words.extend_from_slice(prompt);
    }
    words[2] = (words.len() as u32 - HEADER_WORDS as u32) * 4;
    let mut out = Vec::with_capacity(words.len() * 4);
    for word in words {
        out.extend_from_slice(&word.to_le_bytes());
    }
    // The magic is first so the buffer starts as words, matching the writer.
    out[..4].copy_from_slice(&MAGIC.to_le_bytes());
    out
}

#[test]
fn a_body_decodes_into_its_requests() {
    let raw = body(&[(7, 8, &[1, 2, 3]), (9, 4, &[5])]);
    let mut b1 = buffers();
    let decoded = decode(&raw, 16, &mut b1).unwrap();
    assert_eq!(decoded.requests.len(), 2);
    assert_eq!(
        decoded.requests[0],
        Request {
            id: 7,
            tokens: 3,
            budget: 8,
            prompt: &[1, 2, 3]
        }
    );
    assert_eq!(decoded.requests[1].prompt, &[5]);
    assert_eq!(decoded.words, raw.len() / 4);
}

#[test]
fn full_context_wire_survives_http_framing_alignment_and_body_decode() {
    let prompt: Vec<u32> = (0..262143).map(|n| n % 248320).collect();
    let raw = body(&[(7, 1, &prompt)]);
    assert!(raw.len() > 128 << 10);
    let head = std::format!(
        "POST /generate/1 HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        raw.len()
    );
    let mut input = head.as_bytes().to_vec();
    input.extend_from_slice(&raw);
    let used =
        match crate::server::http::head(&input, input.len(), crate::server::stage::INPUT_BYTES) {
            crate::server::http::Progress::Complete { route, body, used } => {
                assert_eq!(route, crate::server::http::Route::Generate(1));
                assert_eq!(body, raw.len());
                used
            }
            other => panic!("full context framing refused: {other:?}"),
        };
    let mut aligned = vec![0; raw.len() / 4];
    let count = align(&input[used..], &mut aligned).unwrap();
    let mut storage = buffers();
    let decoded = decode_words(&aligned[..count], &input[used..], 16, &mut storage).unwrap();
    assert_eq!(decoded.requests.len(), 1);
    assert_eq!(decoded.requests[0].prompt, &prompt);
    assert_eq!(decoded.requests[0].budget, 1);
    // The normal JSON client can send six-digit vocabulary IDs separated
    // by comma-space, plus its model/sampling envelope, before tokenization.
    let json_bytes = 8 * prompt.len() + 256;
    let head = std::format!("POST /generate/1 HTTP/1.1\r\nContent-Length: {json_bytes}\r\n\r\n");
    assert!(
        matches!(crate::server::http::head(head.as_bytes(), head.len(), crate::server::stage::INPUT_BYTES),
        crate::server::http::Progress::Complete { body, .. } if body == json_bytes)
    );
}

#[test]
fn decoder_ids_are_not_bounded_by_the_bodys_row_capacity() {
    // Serving credit grows independently of rows in this one body. These
    // IDs include the original stalled guest's decoder IDs 129..137.
    for id in (129..=137).chain([257, u32::MAX]) {
        let raw = body(&[(id, 128, &[42; 128])]);
        let mut storage = buffers();
        let decoded = decode(&raw, 1, &mut storage).unwrap();
        assert_eq!(decoded.requests.len(), 1);
        assert_eq!(decoded.requests[0].id, id);
        assert_eq!(decoded.requests[0].tokens, 128);
        assert_eq!(decoded.requests[0].budget, 128);
    }
    // Row/storage bounds and duplicate identities still have their original
    // meaning; accepting a large identifier grants no extra rows.
    let mut storage = buffers();
    assert_eq!(
        decode(&body(&[(129, 1, &[1]), (137, 1, &[2])]), 1, &mut storage),
        Err(Error::Invalid)
    );
    let mut storage = buffers();
    assert_eq!(
        decode(&body(&[(137, 1, &[1]), (137, 1, &[2])]), 2, &mut storage),
        Err(Error::Invalid)
    );
}

#[test]
fn a_bad_magic_or_version_is_refused() {
    let _slots = buffers();
    let mut raw = body(&[(1, 1, &[1])]);
    raw[..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    let mut b2 = buffers();
    assert_eq!(decode(&raw, 16, &mut b2), Err(Error::Invalid));
    let mut raw = body(&[(1, 1, &[1])]);
    raw[4..8].copy_from_slice(&8u32.to_le_bytes());
    let mut b3 = buffers();
    assert_eq!(decode(&raw, 16, &mut b3), Err(Error::Invalid));
}

#[test]
fn a_payload_length_that_disagrees_with_the_body_is_refused() {
    let _slots = buffers();
    let mut raw = body(&[(1, 1, &[1])]);
    raw[8..12].copy_from_slice(&4u32.to_le_bytes());
    let mut b4 = buffers();
    assert_eq!(decode(&raw, 16, &mut b4), Err(Error::Invalid));
}

#[test]
fn a_body_whose_length_is_not_whole_words_is_refused() {
    let _slots = buffers();
    let raw = body(&[(1, 1, &[1])]);
    let mut b5 = buffers();
    assert_eq!(
        decode(&raw[..raw.len() - 1], 16, &mut b5),
        Err(Error::Invalid)
    );
    let mut b6 = buffers();
    assert_eq!(decode(&raw[..12], 16, &mut b6), Err(Error::Invalid));
}

#[test]
fn a_count_of_zero_or_over_capacity_is_refused() {
    let _slots = buffers();
    let mut b7 = buffers();
    assert_eq!(decode(&body(&[]), 16, &mut b7), Err(Error::Invalid));
    let two = body(&[(1, 1, &[1]), (2, 1, &[2])]);
    let mut b8 = buffers();
    assert_eq!(
        decode(&two, 1, &mut b8),
        Err(Error::Invalid),
        "over the Instance's batch"
    );
    let mut b9 = buffers();
    assert_eq!(decode(&two, 2, &mut b9).unwrap().requests.len(), 2);
}

#[test]
fn the_tokenizers_zero_ids_decode_before_adoption() {
    // The text component writes 0 for every id and assigns each one its slot,
    // so a body of zeros is the normal pre-adoption case.
    let mut b = buffers();
    let raw = body(&[(0, 1, &[1]), (0, 1, &[2])]);
    let decoded = decode(&raw, 16, &mut b).unwrap();
    assert_eq!(decoded.requests.len(), 2);
    assert_eq!(decoded.requests[0].id, 0);
}

#[test]
fn a_repeated_nonzero_request_id_is_refused() {
    // Once ids are assigned, a repeat leaves the second Request unreachable.
    let mut b11 = buffers();
    assert_eq!(
        decode(&body(&[(4, 1, &[1]), (4, 1, &[2])]), 16, &mut b11),
        Err(Error::Invalid),
        "the second Request would be unreachable"
    );
}

#[test]
fn a_request_with_no_tokens_is_refused() {
    let _slots = buffers();
    let mut words: Vec<u32> = vec![MAGIC, VERSION, 8, 1, 1, 0, 1];
    words[2] = 8;
    let mut raw = Vec::new();
    for word in words {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    let mut b12 = buffers();
    assert_eq!(decode(&raw, 16, &mut b12), Err(Error::Invalid));
}

#[test]
fn a_prompt_that_runs_past_the_body_is_refused() {
    let _slots = buffers();
    let mut raw = body(&[(1, 1, &[1])]);
    // Claim four prompt tokens when only one is present.
    raw[20..24].copy_from_slice(&4u32.to_le_bytes());
    let mut b13 = buffers();
    assert_eq!(decode(&raw, 16, &mut b13), Err(Error::Invalid));
}

#[test]
fn trailing_words_are_refused() {
    let mut slots = buffers();
    let raw = body(&[(1, 1, &[1])]);
    let mut longer = raw.clone();
    longer.extend_from_slice(&0u32.to_le_bytes());
    // The payload word no longer matches the body length.
    assert_eq!(decode(&longer, 16, &mut slots), Err(Error::Invalid));
}

#[test]
fn a_prompt_of_the_exact_batch_width_decodes() {
    let _slots = buffers();
    let prompt: Vec<u32> = (0..16).collect();
    let raw = body(&[(1, 16, &prompt)]);
    let mut b14 = buffers();
    let decoded = decode(&raw, 16, &mut b14).unwrap();
    assert_eq!(decoded.requests[0].prompt, &prompt[..]);

    #[test]
    fn a_body_the_text_component_writes_decodes_unchanged() {
        // `os/server/text` writes this exact word sequence: magic, version,
        // payload, count, then `id=0, tokens, budget, prompt` per row. The ids
        // stay 0 until adoption assigns them.
        let prompt: Vec<u32> = vec![100, 200, 300];
        let words: Vec<u32> = vec![
            MAGIC,
            VERSION,
            (4 + 3 + prompt.len() as u32) * 4,
            1,
            0,
            prompt.len() as u32,
            64,
        ]
        .into_iter()
        .chain(prompt.iter().copied())
        .collect();
        let mut raw = Vec::new();
        for word in &words {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        let mut buffer = buffers();
        let decoded = decode(&raw, 16, &mut buffer).unwrap();
        assert_eq!(decoded.requests.len(), 1);
        let row = decoded.requests[0];
        assert_eq!((row.id, row.budget), (0, 64));
        assert_eq!(row.prompt, &prompt[..]);
    }
}
