// SPDX-License-Identifier: MIT
//! HTTP framing for the owner loop: request head, body length, keep-alive.
//!
//! The owner reads bytes from the polled NIC and hands them here; this module
//! decides when a head is complete, what route it names, and how many body
//! bytes to expect. It allocates nothing and reads no clock: the owner owns
//! storage and time, so a parse is a pure function of (bytes, capacity).

/// A request head longer than this is rejected rather than grown.
pub const HEAD_BYTES: usize = 16 << 10;
/// The largest body `/generate` accepts. Context limits belong to the Image.
pub const BODY_BYTES: usize = 128 << 10;

/// The control paths the owner answers. A path it does not name is
/// `Unknown`, and the owner answers 404 rather than a fabricated receipt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ControlPath {
    /// `GET /modelos/control/native-images`: the catalogue's Image list.
    NativeImages,
    /// `GET /modelos/control/stats`: the Instance snapshot every scene
    /// reads before it names an Instance to unload, load or address.
    Stats,
    /// A `control/` path this build has no handler for.
    Other,
}

/// How a lifecycle route named its Instance: the registry's number, or a
/// model name the connection carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Name {
    Id(u64),
    Key,
    /// No Instance was named: the one a single-model boot created.
    First,
}

/// The route a request line names. Anything the owner does not serve is
/// `Unknown`, which it answers 404 to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    /// `POST /generate` and `POST /generate/<instance>`; carries the ordinal.
    Generate(u64),
    /// `GET|POST /modelos/control/<name>`: a control request, no body.
    /// The path after `control/` names which answer it gets, so the reply
    /// does not have to re-parse the line it was classified from: the
    /// catalogue's Image list, or the Instance snapshot.
    Control(ControlPath),
    /// Existing Instance lifecycle: command acceptance is not completion.
    /// `Name::Id` names the Instance the registry assigned; `Name::Key` names
    /// a model, whose Instance is resolved from `Connection::name`.
    Park(Name),
    Activate(Name),
    Instance(Name),
    /// Hide cached prefixes from new Requests; existing readers retain ownership.
    PrefixFlush(Name),
    /// Request a Move of one saved, unleased RAM prefix onto its bound medium.
    PrefixSpill(Name),
    /// `POST /modelos/control/load/<instance or name>`: activate a parked
    /// Instance, which is the same lifecycle verb `Activate` is.
    Load(Name),
    /// Create a new Instance from the first or explicitly selected Image source.
    Copy(Option<u64>),
    /// Inspect a previously accepted creation, never drive it from HTTP.
    LoadOperation(u64),
    /// `POST /modelos/control/unload/<instance or name>`: quiesce, retire and
    /// release the registry entry.
    Unload(Name),
    /// `GET /modelos_stats`.
    Stats,
    /// `POST /modelos_profile/reset`, `POST /modelos_profile/kernels`.
    ProfileReset {
        kernels: bool,
    },
    /// `POST /modelos_gpu_path/<mode>`: auto, captured, native.
    GpuPath(u32),
    /// `POST /modelos/control/policy/<instance>/<name>`: select the policy
    /// this Instance runs, answering the name and the placement table it
    /// now holds.
    Policy {
        instance: u64,
        policy: crate::engine::Policy,
    },
    /// `POST /flush_cache`: the SGLang dialect's cache reset, which the
    /// harness posts before every measured batch. The C server ran the
    /// prefix flush and answered `{}`; the Rust port dropped the route, so a
    /// client got 404 and exited before measuring.
    FlushCache,
    /// `POST /modelos/control/probe/copy`: post one copy on a copy-engine
    /// channel over a mapping in the owner's Space; the answer is the
    /// owner's `ROLE_COPY_PROBE` line (docs/design-status.md part 12).
    CopyProbe,
    /// `GET /server_info`: the harness reads `internal_states` from it and
    /// fails when the request itself fails. The C server answered
    /// `{"internal_states":[]}`.
    ServerInfo,
    /// Anything else: the owner answers 404 and closes.
    Unknown,
}

impl Route {
    /// Whether the control plane answers this route.
    ///
    /// A route the owner classifies and nothing answers is a client waiting
    /// out its timeout, which is how three scene requests hung (the Instance
    /// snapshot, the profile reset, the GPU path). `Generate` is the one
    /// classified route a different stage answers: `stage::drain` frames it,
    /// so the control plane must leave it alone. Every other route, including
    /// `Unknown`, is answered here: a client that gets no answer waits, and a
    /// client that gets 200 believes the verb happened.
    pub fn control_plane(self) -> bool {
        match self {
            Route::Generate(_) => false,
            Route::Control(_)
            | Route::Park(_)
            | Route::Activate(_)
            | Route::Instance(_)
            | Route::PrefixFlush(_)
            | Route::PrefixSpill(_)
            | Route::Load(_)
            | Route::Copy(_)
            | Route::LoadOperation(_)
            | Route::Unload(_)
            | Route::Stats
            | Route::ProfileReset { .. }
            | Route::GpuPath(_)
            | Route::Policy { .. }
            | Route::FlushCache
            | Route::CopyProbe
            | Route::ServerInfo
            | Route::Unknown => true,
        }
    }

    /// Whether this build serves this route. `Unknown` and a `control/` path
    /// with no handler are answered 404 rather than with a receipt for a verb
    /// nothing performed.
    pub fn served(self) -> bool {
        !matches!(self, Route::Unknown | Route::Control(ControlPath::Other))
    }
}

/// What one pass over a connection's buffered bytes concluded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Progress {
    /// More bytes are needed; the connection keeps reading.
    Pending,
    /// A complete head was parsed. `used` bytes belong to it, so the owner can
    /// keep a pipelined request that followed it.
    Complete {
        route: Route,
        used: usize,
        body: usize,
    },
    /// The head is malformed, or too long to complete.
    Invalid,
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn find_from(haystack: &[u8], needle: &[u8], at: usize) -> Option<usize> {
    let at = at.min(haystack.len());
    find(&haystack[at..], needle).map(|index| index + at)
}

/// A request-line path and the value that follows a prefix, if it matches.
fn after<'a>(line: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    line.strip_prefix(prefix)
}

/// Parse one decimal ordinal, as `/generate/<instance>` carries it.
pub fn ordinal(text: &[u8]) -> Option<u64> {
    if text.is_empty() || text.len() > 20 {
        return None;
    }
    let mut value = 0u64;
    for &byte in text {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}

/// The `Content-Length` of a head whose `\r\n\r\n` ends at `head`. A request
/// with no such header has no body, which is what every control route needs.
/// A second length header, a non-numeric value, or `Transfer-Encoding` is a
/// framing conflict the owner answers 400 to.
pub fn body_length(head: &[u8]) -> Result<usize, ()> {
    let mut seen = false;
    let mut value = 0usize;
    let mut at = match find(head, b"\r\n") {
        Some(index) => index + 2,
        None => return Ok(0),
    };
    while let Some(end) = find_from(head, b"\r\n", at) {
        let line = &head[at..end];
        if line.is_empty() {
            break;
        }
        if line.len() >= 18 && line[..18].eq_ignore_ascii_case(b"Transfer-Encoding:") {
            return Err(());
        }
        if line.len() >= 15 && line[..15].eq_ignore_ascii_case(b"Content-Length:") {
            if seen {
                return Err(());
            }
            seen = true;
            let mut digits = &line[15..];
            while let [b' ' | b'\t', rest @ ..] = digits {
                digits = rest;
            }
            if digits.is_empty() || digits.len() > 19 {
                return Err(());
            }
            value = 0;
            for &byte in digits {
                if !byte.is_ascii_digit() {
                    return Err(());
                }
                value = value
                    .checked_mul(10)
                    .and_then(|held| held.checked_add(usize::from(byte - b'0')))
                    .ok_or(())?;
            }
        }
        at = end + 2;
    }
    Ok(value)
}

/// Classify a request line. `line` runs from the method to the last path byte.
pub fn route(line: &[u8]) -> Route {
    if after(line, b"POST /modelos/control/copies/post ").is_some() {
        return Route::Copy(None);
    }
    for (prefix, copy) in [
        (b"POST /modelos/control/copies/post/".as_slice(), true),
        (b"GET /modelos/control/loads/".as_slice(), false),
    ] {
        if let Some(rest) = after(line, prefix) {
            let end = rest.iter().position(|b| *b == b' ').unwrap_or(rest.len());
            return ordinal(&rest[..end])
                .filter(|id| *id != 0)
                .map_or(Route::Unknown, |id| {
                    if copy {
                        Route::Copy(Some(id))
                    } else {
                        Route::LoadOperation(id)
                    }
                });
        }
    }
    if after(line, b"POST /generate ").is_some() {
        return Route::Generate(0);
    }
    if let Some(rest) = after(line, b"POST /generate/") {
        // The ordinal runs to the space before the version.
        let end = rest.iter().position(|&b| b == b' ').unwrap_or(rest.len());
        return ordinal(&rest[..end]).map_or(Route::Unknown, Route::Generate);
    }
    // A lifecycle verb names its Instance by number or by model name. The
    // name form is what a scene writes (`/modelos/control/park/Qwen3.8-Flash-Next`),
    // and the number the registry gave that Instance is only knowable once the
    // head is complete, so `Named` carries the name and `Connection` keeps it.
    for (prefix, kind) in [
        (b"POST /modelos/control/park/".as_slice(), 0),
        (b"POST /modelos/control/activate/".as_slice(), 1),
        (b"GET /modelos/control/state/".as_slice(), 2),
        (b"POST /modelos/control/prefix-flush/".as_slice(), 3),
        (b"POST /modelos/control/load/".as_slice(), 4),
        (b"POST /modelos/control/unload/".as_slice(), 5),
        (b"POST /modelos/control/prefix-spill/".as_slice(), 6),
    ] {
        if let Some(rest) = after(line, prefix) {
            let end = rest.iter().position(|b| *b == b' ').unwrap_or(rest.len());
            let key = &rest[..end];
            if let Some(id) = ordinal(key).filter(|id| *id != 0) {
                return match kind {
                    0 => Route::Park(Name::Id(id)),
                    1 => Route::Activate(Name::Id(id)),
                    2 => Route::Instance(Name::Id(id)),
                    3 => Route::PrefixFlush(Name::Id(id)),
                    4 => Route::Load(Name::Id(id)),
                    5 => Route::Unload(Name::Id(id)),
                    _ => Route::PrefixSpill(Name::Id(id)),
                };
            } else if key.iter().all(u8::is_ascii_digit) {
                // Digits that are not an ordinal are not a model name either:
                // `park/0` names no Instance, which the owner answers 404 to.
                return Route::Unknown;
            } else if !key.is_empty()
                && key.len() <= crate::server::stage::NAMED_BYTES
                && !key.contains(&b'/')
            {
                return match kind {
                    0 => Route::Park(Name::Key),
                    1 => Route::Activate(Name::Key),
                    2 => Route::Instance(Name::Key),
                    3 => Route::PrefixFlush(Name::Key),
                    4 => Route::Load(Name::Key),
                    5 => Route::Unload(Name::Key),
                    _ => Route::PrefixSpill(Name::Key),
                };
            }
            return Route::Unknown;
        }
    }
    if let Some(rest) = after(line, b"GET /modelos/control/") {
        let end = rest.iter().position(|&b| b == b' ').unwrap_or(rest.len());
        // The path, not the first segment after `control/`, decides the
        // answer: `stats` and `native-images` are both one segment, and a
        // prefix match on `/modelos/control/` alone would have answered
        // `stats` with the Image list.
        return Route::Control(match &rest[..end] {
            b"native-images" => ControlPath::NativeImages,
            b"stats" => ControlPath::Stats,
            _ => ControlPath::Other,
        });
    }
    // `POST /modelos/control/policy/<instance>/<name>` selects the Instance's
    // policy. Every committed Flash scene posts it, so a 404 here stops the
    // run before its first request. The name is resolved
    // by the engine, which is the only place that knows which names it runs.
    if let Some(rest) = after(line, b"POST /modelos/control/policy/") {
        let slash = rest.iter().position(|&b| b == b'/').unwrap_or(rest.len());
        let Some(instance) = ordinal(&rest[..slash]).filter(|id| *id != 0) else {
            return Route::Unknown;
        };
        let tail = rest.get(slash + 1..).unwrap_or(&[]);
        let end = tail.iter().position(|&b| b == b' ').unwrap_or(tail.len());
        return match crate::engine::Policy::named(&tail[..end]) {
            Some(policy) => Route::Policy { instance, policy },
            None => Route::Unknown,
        };
    }
    // The bare verb names no Instance: a scene writes it for the one Instance
    // a single-model boot created, and `first_instance` is that Instance.
    for (verb, route) in [
        (b"POST /modelos/control/park ".as_slice(), 0),
        (b"POST /modelos/control/load ".as_slice(), 1),
        (b"POST /modelos/control/unload ".as_slice(), 2),
    ] {
        if after(line, verb).is_some() {
            return match route {
                0 => Route::Park(Name::First),
                1 => Route::Load(Name::First),
                _ => Route::Unload(Name::First),
            };
        }
    }
    if after(line, b"POST /modelos/control/probe/copy ").is_some() {
        return Route::CopyProbe;
    }
    if after(line, b"POST /modelos/control/").is_some() {
        return Route::Control(ControlPath::Other);
    }
    if after(line, b"GET /modelos_stats ").is_some() {
        return Route::Stats;
    }
    if after(line, b"POST /modelos_profile/reset ").is_some() {
        return Route::ProfileReset { kernels: false };
    }
    if after(line, b"POST /modelos_profile/kernels ").is_some() {
        return Route::ProfileReset { kernels: true };
    }
    if let Some(rest) = after(line, b"POST /modelos_gpu_path/") {
        return Route::GpuPath(match rest {
            [b'a', b'u', b't', b'o', b' ', ..] => 0,
            [b'c', b'a', b'p', b't', b'u', b'r', b'e', b'd', b' ', ..] => 1,
            [b'n', b'a', b't', b'i', b'v', b'e', b' ', ..] => 2,
            _ => return Route::Unknown,
        });
    }
    if after(line, b"POST /flush_cache ").is_some() {
        return Route::FlushCache;
    }
    if after(line, b"GET /server_info ").is_some() {
        return Route::ServerInfo;
    }
    Route::Unknown
}

/// The model name a lifecycle request line carries, or empty when the route
/// named a number. `route` already decided that it is a name, so this reads
/// the segment after the verb's own prefix and before the version or query.
pub fn named_key(line: &[u8]) -> &[u8] {
    // `line` runs from the method to the version: `POST <path> HTTP/1.1`.
    let Some(first) = line.iter().position(|b| *b == b' ') else {
        return &[];
    };
    let rest = &line[first + 1..];
    let Some(end) = rest.iter().position(|b| *b == b' ') else {
        return &[];
    };
    let path = &rest[..end];
    let Some(at) = path.iter().rposition(|b| *b == b'/') else {
        return &[];
    };
    &path[at + 1..]
}

/// Progress one connection's buffered head. `have` is how many bytes are
/// buffered; `capacity` is the head buffer's size.
pub fn head(bytes: &[u8], have: usize, capacity: usize) -> Progress {
    let have = have.min(bytes.len());
    let buffered = &bytes[..have];
    match find(buffered, b"\r\n\r\n") {
        Some(end) => {
            let used = end + 4;
            let line_end = find(buffered, b"\r\n").unwrap_or(end);
            let route = route(&buffered[..line_end]);
            match body_length(&buffered[..used]) {
                Ok(body) => Progress::Complete { route, used, body },
                Err(()) => Progress::Invalid,
            }
        }
        None if have >= capacity => Progress::Invalid,
        None => Progress::Pending,
    }
}

/// The status lines a reply can carry. A route the owner classifies but
/// does not serve is a 404, never a 200 with a fabricated receipt: a scene
/// that sees 200 believes the verb happened.
pub const OK: &[u8] = b"HTTP/1.1 200 OK\r\n";
pub const NOT_FOUND: &[u8] = b"HTTP/1.1 404 Not Found\r\n";

/// A complete JSON response with its `Content-Length`, under `status`.
pub fn content_length(status: &[u8], value: usize, out: &mut [u8]) -> Option<usize> {
    let mut text = [0u8; 20];
    let mut at = text.len();
    let mut value = value;
    loop {
        at -= 1;
        text[at] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    let digits = &text[at..];
    let capacity = out.len();
    let fixed = b"Content-Type: application/json\r\nContent-Length: ";
    let tail = b"\r\nConnection: keep-alive\r\n\r\n";
    if capacity < status.len() + fixed.len() + digits.len() + tail.len() {
        return None;
    }
    let mut cursor = 0;
    for part in [status, &fixed[..], digits, &tail[..]] {
        out[cursor..cursor + part.len()].copy_from_slice(part);
        cursor += part.len();
    }
    Some(cursor)
}

/// The SSE response head `/generate` writes once its batch is admitted.
pub const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";

/// The chunk delimiter before a frame and the empty chunk after it.
pub const CHUNK_TAIL: &[u8] = b"\r\n";

/// A terminal chunk, which ends a chunked body without closing the connection.
pub const CHUNK_END: &[u8] = b"0\r\n\r\n";

/// Write one SSE event frame into `out` as a single chunk. Returns the bytes
/// written: header, payload, then the chunk delimiter. The payload is the
/// caller's already-serialized `data: ...\n\n`.
pub fn chunk(payload: &[u8], out: &mut [u8]) -> Option<usize> {
    chunk_parts(&[payload], out)
}

/// Frame borrowed payload pieces through the same HTTP encoder, without a
/// temporary allocation. The fallback SSE producer supplies prefix/text/tail.
pub fn chunk_parts(parts: &[&[u8]], out: &mut [u8]) -> Option<usize> {
    let payload_bytes = parts
        .iter()
        .try_fold(0usize, |n, p| n.checked_add(p.len()))?;
    let mut digits = [0u8; 8];
    let mut at = digits.len();
    let mut value = payload_bytes;
    loop {
        at -= 1;
        digits[at] = b"0123456789abcdef"[(value & 0xf) as usize];
        value >>= 4;
        if value == 0 {
            break;
        }
    }
    let size = &digits[at..];
    if out.len() < size.len().checked_add(4)?.checked_add(payload_bytes)? {
        return None;
    }
    out[..size.len()].copy_from_slice(size);
    out[size.len()..size.len() + 2].copy_from_slice(b"\r\n");
    let start = size.len() + 2;
    let mut end = start;
    for part in parts {
        out[end..end + part.len()].copy_from_slice(part);
        end += part.len();
    }
    out[end..end + 2].copy_from_slice(b"\r\n");
    Some(end + 2)
}
