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
        !matches!(self, Route::Generate(_))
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
pub enum Progress<'a> {
    /// More bytes are needed; the connection keeps reading.
    Pending,
    /// A complete head was parsed. `used` bytes belong to it, so the owner can
    /// keep a pipelined request that followed it.
    Complete {
        route: Route,
        used: usize,
        body: usize,
        name: &'a [u8],
        deadline_ms: Option<u64>,
        token_interval_ms: Option<u64>,
    },
    /// The head is malformed, or too long to complete.
    Invalid,
}

/// The headers one head may carry. Real clients send a handful; a head with
/// more than this is refused, the way one longer than `HEAD_BYTES` is.
const HEADERS: usize = 64;

/// Parse one decimal ordinal, as `/generate/<instance>` carries it.
pub fn ordinal(text: &[u8]) -> Option<u64> {
    let (value, used) = atoi::FromRadix10Checked::from_radix_10_checked(text);
    (used == text.len() && !text.is_empty()).then_some(value?)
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

#[cfg(test)]
pub(crate) fn route(line: &[u8]) -> Route {
    let head_bytes = [line, b"\r\n\r\n"].concat();
    match head(&head_bytes, head_bytes.len(), HEAD_BYTES) {
        Progress::Complete { route, .. } => route,
        _ => Route::Unknown,
    }
}

/// Progress one connection's buffered head. `have` is how many bytes are
/// buffered; `capacity` is the head buffer's size.
pub fn head(bytes: &[u8], have: usize, capacity: usize) -> Progress<'_> {
    let have = have.min(bytes.len());
    let buffered = &bytes[..have];
    let mut headers = [httparse::EMPTY_HEADER; HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(buffered) {
        Ok(httparse::Status::Complete(used)) => {
            let (Some(method), Some(path)) = (request.method, request.path) else {
                return Progress::Invalid;
            };
            let route = route_of(method, path);
            let name = match route {
                Route::Park(Name::Key)
                | Route::Activate(Name::Key)
                | Route::Instance(Name::Key)
                | Route::PrefixFlush(Name::Key)
                | Route::PrefixSpill(Name::Key)
                | Route::Load(Name::Key)
                | Route::Unload(Name::Key) => {
                    path.rsplit('/').next().unwrap_or_default().as_bytes()
                }
                _ => &[],
            };
            let (mut body, mut deadline, mut interval) = (None, None, None);
            for header in request.headers {
                let name = header.name;
                if name.eq_ignore_ascii_case("transfer-encoding") {
                    return Progress::Invalid;
                }
                let slot = if name.eq_ignore_ascii_case("content-length") {
                    &mut body
                } else if name.eq_ignore_ascii_case("x-deadline-ms") {
                    &mut deadline
                } else if name.eq_ignore_ascii_case("x-token-interval-ms") {
                    &mut interval
                } else {
                    continue;
                };
                *slot = if slot.is_none() && header.value.len() <= 19 {
                    Some(ordinal(header.value))
                } else {
                    Some(None)
                };
            }
            let body = match body.unwrap_or(Some(0)).and_then(|n| usize::try_from(n).ok()) {
                Some(body) => body,
                None => return Progress::Invalid,
            };
            Progress::Complete {
                route,
                used,
                body,
                name,
                deadline_ms: deadline.flatten(),
                token_interval_ms: interval.flatten(),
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

/// The terminal SSE event and the HTTP zero chunk.
pub(crate) const SSE_END: &[u8] = b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";

pub(crate) fn terminal(out: &mut [u8]) -> Option<usize> {
    out.get_mut(..SSE_END.len())?.copy_from_slice(SSE_END);
    Some(SSE_END.len())
}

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
