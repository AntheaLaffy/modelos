// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use std::{vec, vec::Vec};

fn storage() -> [Request<'static>; MAX_REQUESTS] {
    [Request { id: 0, tokens: 0, budget: 0, prompt: &[] }; MAX_REQUESTS]
}

fn body(rows: &[(u32, u32, &[u32])]) -> Vec<u32> {
    let mut words = vec![MAGIC, VERSION, 0, rows.len() as u32];
    for &(id, budget, prompt) in rows {
        words.extend([id, prompt.len() as u32, budget]);
        words.extend_from_slice(prompt);
    }
    words[2] = ((words.len() - HEADER_WORDS) * 4) as u32;
    words
}

#[test]
fn a_body_decodes_into_its_requests() {
    let words = body(&[(7, 8, &[1, 2, 3]), (9, 4, &[5])]);
    let mut storage = storage();
    let rows = decode(&words, 16, &mut storage).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], Request { id: 7, tokens: 3, budget: 8, prompt: &[1, 2, 3] });
    assert_eq!(rows[1].prompt, &[5]);
}

#[test]
fn full_context_wire_survives_http_framing_alignment_and_body_decode() {
    use crate::server::http::{self, Progress, Route};

    let prompt: Vec<u32> = (0..262143).map(|n| n % 248320).collect();
    let words = body(&[(7, 1, &prompt)]);
    let wire_bytes = words.len() * 4;
    assert!(wire_bytes > 128 << 10);
    let head = std::format!("POST /generate/1 HTTP/1.1\r\nContent-Length: {wire_bytes}\r\n\r\n");
    let mut input = head.as_bytes().to_vec();
    input.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    let capacity = crate::server::stage::INPUT_BYTES;
    let Progress::Complete { route, body, used, .. } = http::head(&input, input.len(), capacity) else {
        panic!("full context framing refused");
    };
    assert_eq!(route, Route::Generate(1));
    assert_eq!(body, wire_bytes);
    let mut aligned = vec![0; words.len()];
    let count = align(&input[used..], &mut aligned).unwrap();
    let mut storage = storage();
    let rows = decode(&aligned[..count], 16, &mut storage).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0].prompt, rows[0].budget), (&prompt[..], 1));
    let json_bytes = 8 * prompt.len() + 256;
    let head = std::format!("POST /generate/1 HTTP/1.1\r\nContent-Length: {json_bytes}\r\n\r\n");
    assert!(matches!(http::head(head.as_bytes(), head.len(), capacity),
        Progress::Complete { body, .. } if body == json_bytes));
}

#[test]
fn decoder_ids_are_independent_of_row_capacity() {
    for id in (129..=137).chain([257, u32::MAX]) {
        let words = body(&[(id, 128, &[42; 128])]);
        let mut storage = storage();
        let rows = decode(&words, 1, &mut storage).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].id, rows[0].tokens, rows[0].budget), (id, 128, 128));
    }
    let words = body(&[(129, 1, &[1]), (137, 1, &[2])]);
    assert_eq!(decode(&words, 1, &mut storage()), Err(Error::Invalid));
    assert_eq!(decode(&words, 2, &mut storage()).unwrap().len(), 2);
}

#[test]
fn the_word_decoder_refuses_invalid_request_layouts() {
    let words = body(&[(1, 1, &[1])]);
    for (index, value) in [
        (0, 0xdead_beef), (1, VERSION - 1), (2, 4), (3, 0),
        (5, 0), (5, 4), (6, 0),
    ] {
        let mut bad = words.clone();
        bad[index] = value;
        assert_eq!(decode(&bad, 16, &mut storage()), Err(Error::Invalid));
    }
    for end in 0..words.len() {
        assert_eq!(decode(&words[..end], 16, &mut storage()), Err(Error::Invalid));
    }
    let mut trailing = words;
    trailing.push(0);
    trailing[2] += 4;
    assert_eq!(decode(&trailing, 16, &mut storage()), Err(Error::Invalid));
    assert_eq!(align(&[0; 31], &mut [0; 8]), Err(Error::Capacity));
}

#[test]
fn adoption_may_repeat_zero_but_requires_distinct_nonzero_ids() {
    let words = body(&[(0, 1, &[1]), (0, 1, &[2])]);
    let rows_storage = &mut storage();
    let rows = decode(&words, 16, rows_storage).unwrap();
    assert_eq!((rows[0].id, rows[1].id), (0, 0));
    let words = body(&[(137, 1, &[1]), (137, 1, &[2])]);
    assert_eq!(decode(&words, 16, &mut storage()), Err(Error::Invalid));
}
