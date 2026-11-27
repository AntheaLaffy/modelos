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
/// Includes a full 262,144-token Request as JSON IDs or binary wire words.
pub const BODY_BYTES: usize = 4 << 20;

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
    /// Explicit class is queued with creation before a channel is assigned.
    CopyClass {
        source: Option<u64>,
        class: crate::engine::policy::schedule::Class,
    },
    CopyConfigured {
        source: Option<u64>,
        class: crate::engine::policy::schedule::Class,
        vram_share: u64,
    },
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
    /// `POST /modelos/control/policy-object/<instance>`: the request's body
    /// is one policy shared object, which the owner maps, relocates and
    /// attaches to the named Instance between Steps. The only control route
    /// that reads a body.
    PolicyObject {
        instance: u64,
    },
    Policy {
        instance: u64,
        policy: crate::engine::Policy,
    },
    /// Intent for newly assigned channels; a retained binding keeps affinity.
    Class {
        instance: u64,
        class: Option<crate::engine::policy::schedule::Class>,
    },
    /// The existing placement share table, in bytes; zero removes the cap.
    VramShare {
        instance: u64,
        bytes: Option<u64>,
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
            | Route::CopyClass { .. }
            | Route::CopyConfigured { .. }
            | Route::LoadOperation(_)
            | Route::Unload(_)
            | Route::Stats
            | Route::ProfileReset { .. }
            | Route::GpuPath(_)
            | Route::Policy { .. }
            | Route::Class { .. }
            | Route::VramShare { .. }
            | Route::PolicyObject { .. }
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

/// The headers one head may carry. Real clients send a handful; a head with
/// more than this is refused, the way one longer than `HEAD_BYTES` is.
const HEADERS: usize = 64;

/// The method and path `httparse` tokenizes from a request line. A line with
/// no head after it is a partial parse, and both fields are set before that.
fn request_line(line: &[u8]) -> Option<(&str, &str)> {
    let mut headers: [httparse::Header<'_>; 0] = [];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(line) {
        // A head with more headers than the array holds still names both.
        Ok(_) | Err(httparse::Error::TooManyHeaders) => {}
        Err(_) => return None,
    }
    Some((request.method?, request.path?))
}

/// Parse one decimal ordinal, as `/generate/<instance>` carries it.
pub fn ordinal(text: &[u8]) -> Option<u64> {
    let (value, used) = atoi::FromRadix10Checked::from_radix_10_checked(text);
    (used == text.len() && !text.is_empty()).then_some(value?)
}

/// The `Content-Length` a parsed head declares. A request with no such
/// header has no body, which is what every control route needs. A second
/// length header, a non-numeric value, or `Transfer-Encoding` is a framing
/// conflict the owner answers 400 to.
fn framing(request: &httparse::Request<'_, '_>) -> Result<usize, ()> {
    let mut value = None;
    for header in request.headers.iter() {
        if header.name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(());
        }
        if header.name.eq_ignore_ascii_case("content-length") {
            if value.is_some() || header.value.is_empty() || header.value.len() > 19 {
                return Err(());
            }
            let (held, used) = atoi::FromRadix10Checked::from_radix_10_checked(header.value);
            let held = held.ok_or(())?;
            if used != header.value.len() {
                return Err(());
            }
            value = Some(held);
        }
    }
    Ok(value.unwrap_or(0))
}

/// The `Content-Length` of a complete head.
pub fn body_length(head: &[u8]) -> Result<usize, ()> {
    let mut headers = [httparse::EMPTY_HEADER; HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(head).map_err(|_| ())? {
        httparse::Status::Complete(_) => framing(&request),
        httparse::Status::Partial => Ok(0),
    }
}

/// The deadline a complete head carries: `X-Deadline-Ms`, the milliseconds
/// after the request arrives by which its first token is due (its TTFT SLO,
/// experiments.md RQ1). A head without one, with two, or with a value that is
/// not one decimal number carries none.
pub fn deadline_ms(head: &[u8]) -> Option<u64> {
    number_header(head, "x-deadline-ms")
}

/// The token interval a complete head carries: `X-Token-Interval-Ms`, the
/// milliseconds each further output token is due after the one before (its
/// TPOT SLO, experiments.md RQ1), under the same rules as `deadline_ms`.
pub fn token_interval_ms(head: &[u8]) -> Option<u64> {
    number_header(head, "x-token-interval-ms")
}

/// The one decimal value of header `name` (lower case) in a complete head.
fn number_header(head: &[u8], name: &str) -> Option<u64> {
    let mut headers = [httparse::EMPTY_HEADER; HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(head) {
        Ok(httparse::Status::Complete(_)) => {}
        _ => return None,
    }
    let mut found = None;
    for header in request.headers.iter() {
        if header.name.eq_ignore_ascii_case(name) {
            if found.is_some() || header.value.is_empty() || header.value.len() > 19 {
                return None;
            }
            let (value, used): (Option<u64>, usize) =
                atoi::FromRadix10Checked::from_radix_10_checked(header.value);
            if used != header.value.len() {
                return None;
            }
            found = Some(value?);
        }
    }
    found
}

/// The route a method and path name.
fn route_of(method: &str, path: &str) -> Route {
    match method {
        "POST" => post_route(path),
        "GET" => get_route(path),
        _ => Route::Unknown,
    }
}

/// A lifecycle path's Instance: the registry's ordinal, or a model name.
fn lifecycle(rest: &str) -> Option<Name> {
    if let Some(id) = ordinal(rest.as_bytes()).filter(|id| *id != 0) {
        return Some(Name::Id(id));
    }
    let bytes = rest.as_bytes();
    // Digits that are not an ordinal are not a model name either:
    // `park/0` names no Instance, which the owner answers 404 to.
    if bytes.is_empty()
        || bytes.len() > crate::server::stage::NAMED_BYTES
        || bytes.iter().all(u8::is_ascii_digit)
        || bytes.contains(&b'/')
    {
        return None;
    }
    Some(Name::Key)
}

fn post_route(path: &str) -> Route {
    if path == "/generate" {
        return Route::Generate(0);
    }
    if let Some(rest) = path.strip_prefix("/generate/") {
        return ordinal(rest.as_bytes()).map_or(Route::Unknown, Route::Generate);
    }
    if path == "/modelos/control/copies/post" {
        return Route::Copy(None);
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/copies/post/") {
        if let Some((selection, bytes)) = rest.rsplit_once('/') {
            if let Some(vram_share) = ordinal(bytes.as_bytes()) {
                let selected = if let Some(name) = selection.strip_prefix("class/") {
                    crate::engine::policy::schedule::Class::named(name).map(|class| (None, class))
                } else if let Some((source, name)) = selection.split_once('/') {
                    ordinal(source.as_bytes())
                        .filter(|id| *id != 0)
                        .zip(crate::engine::policy::schedule::Class::named(name))
                        .map(|(source, class)| (Some(source), class))
                } else {
                    None
                };
                if let Some((source, class)) = selected {
                    return Route::CopyConfigured {
                        source,
                        class,
                        vram_share,
                    };
                }
            }
        }
        if let Some(name) = rest.strip_prefix("class/") {
            return crate::engine::policy::schedule::Class::named(name).map_or(
                Route::Unknown,
                |class| Route::CopyClass {
                    source: None,
                    class,
                },
            );
        }
        if let Some((source, name)) = rest.split_once('/') {
            return match (
                ordinal(source.as_bytes()).filter(|id| *id != 0),
                crate::engine::policy::schedule::Class::named(name),
            ) {
                (Some(source), Some(class)) => Route::CopyClass {
                    source: Some(source),
                    class,
                },
                _ => Route::Unknown,
            };
        }
        return ordinal(rest.as_bytes())
            .filter(|id| *id != 0)
            .map_or(Route::Unknown, |id| Route::Copy(Some(id)));
    }
    // A lifecycle verb names its Instance by number or by model name. The
    // name form is what a scene writes (`/modelos/control/park/Qwen3.8-Flash-Next`),
    // and the number the registry gave that Instance is only knowable once the
    // head is complete, so `Name::Key` carries the name and `Connection`
    // keeps it.
    for (prefix, verb) in [
        ("/modelos/control/park/", 0),
        ("/modelos/control/activate/", 1),
        ("/modelos/control/prefix-flush/", 2),
        ("/modelos/control/load/", 3),
        ("/modelos/control/unload/", 4),
        ("/modelos/control/prefix-spill/", 5),
    ] {
        if let Some(rest) = path.strip_prefix(prefix) {
            let Some(name) = lifecycle(rest) else {
                return Route::Unknown;
            };
            return match verb {
                0 => Route::Park(name),
                1 => Route::Activate(name),
                2 => Route::PrefixFlush(name),
                3 => Route::Load(name),
                4 => Route::Unload(name),
                _ => Route::PrefixSpill(name),
            };
        }
    }
    // `POST /modelos/control/policy/<instance>/<name>` selects the Instance's
    // policy. Every committed Flash scene posts it, so a 404 here stops the
    // run before its first request. The name is resolved by the engine, which
    // is the only place that knows which names it runs; a knob path names no
    // policy, because a policy writes its own table.
    if let Some(rest) = path.strip_prefix("/modelos/control/policy-object/") {
        return ordinal(rest.as_bytes())
            .filter(|id| *id != 0)
            .map_or(Route::Unknown, |instance| Route::PolicyObject { instance });
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/class/") {
        return match rest.split_once('/') {
            Some((id, name)) => match (
                ordinal(id.as_bytes()).filter(|id| *id != 0),
                crate::engine::policy::schedule::Class::named(name),
            ) {
                (Some(instance), Some(class)) => Route::Class {
                    instance,
                    class: Some(class),
                },
                _ => Route::Unknown,
            },
            None => Route::Unknown,
        };
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/vram-share/") {
        return match rest.split_once('/') {
            Some((id, bytes)) => match (
                ordinal(id.as_bytes()).filter(|id| *id != 0),
                ordinal(bytes.as_bytes()),
            ) {
                (Some(instance), Some(bytes)) => Route::VramShare {
                    instance,
                    bytes: Some(bytes),
                },
                _ => Route::Unknown,
            },
            None => Route::Unknown,
        };
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/policy/") {
        let Some((instance, name)) = rest.split_once('/') else {
            return Route::Unknown;
        };
        let Some(instance) = ordinal(instance.as_bytes()).filter(|id| *id != 0) else {
            return Route::Unknown;
        };
        return match crate::engine::Policy::named(name.as_bytes()) {
            Some(policy) => Route::Policy { instance, policy },
            None => Route::Unknown,
        };
    }
    // The bare verb names no Instance: a scene writes it for the one Instance
    // a single-model boot created, and `first_instance` is that Instance.
    if let Some(route) = match path {
        "/modelos/control/park" => Some(Route::Park(Name::First)),
        "/modelos/control/load" => Some(Route::Load(Name::First)),
        "/modelos/control/unload" => Some(Route::Unload(Name::First)),
        "/modelos/control/probe/copy" => Some(Route::CopyProbe),
        "/modelos_profile/reset" => Some(Route::ProfileReset { kernels: false }),
        "/modelos_profile/kernels" => Some(Route::ProfileReset { kernels: true }),
        "/flush_cache" => Some(Route::FlushCache),
        _ => None,
    } {
        return route;
    }
    if let Some(mode) = path.strip_prefix("/modelos_gpu_path/") {
        return Route::GpuPath(match mode {
            "auto" => 0,
            "captured" => 1,
            "native" => 2,
            _ => return Route::Unknown,
        });
    }
    if path.starts_with("/modelos/control/") {
        return Route::Control(ControlPath::Other);
    }
    Route::Unknown
}

fn get_route(path: &str) -> Route {
    if let Some(rest) = path.strip_prefix("/modelos/control/vram-share/") {
        return ordinal(rest.as_bytes())
            .filter(|id| *id != 0)
            .map_or(Route::Unknown, |instance| Route::VramShare {
                instance,
                bytes: None,
            });
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/class/") {
        return ordinal(rest.as_bytes())
            .filter(|id| *id != 0)
            .map_or(Route::Unknown, |instance| Route::Class {
                instance,
                class: None,
            });
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/loads/") {
        return ordinal(rest.as_bytes())
            .filter(|id| *id != 0)
            .map_or(Route::Unknown, Route::LoadOperation);
    }
    if let Some(rest) = path.strip_prefix("/modelos/control/state/") {
        return lifecycle(rest).map_or(Route::Unknown, Route::Instance);
    }
    // The path, not the first segment after `control/`, decides the answer:
    // `stats` and `native-images` are both one segment, and a prefix match on
    // `/modelos/control/` alone would have answered `stats` with the Image
    // list.
    if let Some(rest) = path.strip_prefix("/modelos/control/") {
        return Route::Control(match rest {
            "native-images" => ControlPath::NativeImages,
            "stats" => ControlPath::Stats,
            _ => ControlPath::Other,
        });
    }
    match path {
        "/modelos_stats" => Route::Stats,
        "/server_info" => Route::ServerInfo,
        _ => Route::Unknown,
    }
}

/// Classify a request line, from the method through the version.
pub fn route(line: &[u8]) -> Route {
    match request_line(line) {
        Some((method, path)) => route_of(method, path),
        None => Route::Unknown,
    }
}

/// The model name a lifecycle request line carries, or empty when the route
/// named a number. `route` already decided that it is a name, so this reads
/// the path's last segment.
pub fn named_key(line: &[u8]) -> &[u8] {
    let Some((_, path)) = request_line(line) else {
        return &[];
    };
    let Some(at) = path.rfind('/') else {
        return &[];
    };
    let tail = &path[at + 1..];
    // The path is a slice of `line`, so the tail is too.
    let from = tail.as_ptr() as usize - line.as_ptr() as usize;
    line.get(from..from + tail.len()).unwrap_or(&[])
}

/// Progress one connection's buffered head. `have` is how many bytes are
/// buffered; `capacity` is the head buffer's size.
pub fn head(bytes: &[u8], have: usize, capacity: usize) -> Progress {
    let have = have.min(bytes.len());
    let buffered = &bytes[..have];
    let mut headers = [httparse::EMPTY_HEADER; HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(buffered) {
        Ok(httparse::Status::Complete(used)) => {
            let (Some(method), Some(path)) = (request.method, request.path) else {
                return Progress::Invalid;
            };
            match framing(&request) {
                Ok(body) => Progress::Complete {
                    route: route_of(method, path),
                    used,
                    body,
                },
                Err(()) => Progress::Invalid,
            }
        }
        Ok(httparse::Status::Partial) if have < capacity => Progress::Pending,
        _ => Progress::Invalid,
    }
}

/// The status lines a reply can carry. A route the owner classifies but
/// does not serve is a 404, never a 200 with a fabricated receipt: a scene
/// that sees 200 believes the verb happened.
pub const OK: &[u8] = b"HTTP/1.1 200 OK\r\n";
pub const NOT_FOUND: &[u8] = b"HTTP/1.1 404 Not Found\r\n";
/// A `/generate` whose KV growth no reclaimable memory could back
/// (`serve::refusal_reply`).
pub const INSUFFICIENT_STORAGE: &[u8] = b"HTTP/1.1 507 Insufficient Storage\r\n";
/// A `/generate` its Instance refuses for good, its context exceeded among
/// them (`serve::refusal_reply`).
pub const BAD_REQUEST: &[u8] = b"HTTP/1.1 400 Bad Request\r\n";

/// A complete JSON response with its `Content-Length`, under `status`.
pub fn content_length(status: &[u8], value: usize, out: &mut [u8]) -> Option<usize> {
    let mut buffer = itoa::Buffer::new();
    let digits = buffer.format(value).as_bytes();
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
    let mut text = [0u8; 2 * core::mem::size_of::<usize>()];
    hex::encode_to_slice(payload_bytes.to_be_bytes(), &mut text).ok()?;
    let lead = text.iter().take_while(|d| **d == b'0').count();
    let size = &text[lead.min(text.len() - 1)..];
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
