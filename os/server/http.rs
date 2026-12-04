// SPDX-License-Identifier: MIT
//! HTTP framing for the owner loop: request head, body length, keep-alive.
//!
//! The owner reads bytes from the polled NIC and hands them here; this module
//! decides when a head is complete, what route it names, and how many body
//! bytes to expect. It allocates nothing and reads no clock: the owner owns
//! storage and time, so a parse is a pure function of (bytes, capacity).
use core::fmt::{self, Write};

/// The shared response buffer for JSON, HTTP heads and chunk sizes.
pub(crate) struct Buffer<'a> {
    pub bytes: &'a mut [u8],
    pub used: usize,
}

impl Write for Buffer<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.used + text.len();
        self.bytes.get_mut(self.used..end).ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.used = end;
        Ok(())
    }
}

/// A request head longer than this is rejected rather than grown.
pub const HEAD_BYTES: usize = 16 << 10;
/// The largest body `/generate` accepts. Context limits belong to the Image.
/// Includes a full 262,144-token Request as JSON IDs or binary wire words.
pub const BODY_BYTES: usize = 4 << 20;

/// How a lifecycle route named its Instance: the registry's number, or a
/// model name the connection carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Name {
    Id(u64),
    Key,
    /// No Instance was named: the one a single-model boot created.
    First,
}

/// What a lifecycle route asks of its Instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verb {
    Park,
    Activate,
    State,
    /// Hide cached prefixes from new Requests; existing readers retain ownership.
    PrefixFlush,
    /// Request a Move of one saved, unleased RAM prefix onto its bound medium.
    PrefixSpill,
    /// Activate a parked Instance, or create one from an Image by name.
    Load,
    /// Quiesce, retire and release the registry entry.
    Unload,
}

/// The route a request line names. Anything the owner does not serve is
/// `Unknown`, which it answers 404 to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    /// `POST /generate` and `POST /generate/<instance>`; carries the ordinal.
    Generate(u64),
    /// `GET /modelos/control/native-images`: the catalogue's Image list.
    NativeImages,
    /// `GET /modelos/control/stats`: the Instance snapshot every scene
    /// reads before it names an Instance to unload, load or address.
    ControlStats,
    /// Existing Instance lifecycle: command acceptance is not completion.
    Lifecycle(Verb, Name),
    /// Create a new Instance from the first or explicitly selected Image source;
    /// an explicit class is queued with creation before a channel is assigned.
    Copy {
        source: Option<u64>,
        class: Option<crate::engine::policy::schedule::Class>,
        vram_share: Option<u64>,
    },
    /// Inspect a previously accepted creation, never drive it from HTTP.
    LoadOperation(u64),
    /// `GET /modelos_stats`.
    Stats,
    /// `POST /modelos_profile/{reset,kernels}` and `POST /modelos_gpu_path/<mode>`:
    /// the harness posts them and reads `{}`.
    Ack,
    /// `POST /modelos/control/policy/<instance>/<name>`: select the policy this Instance runs,
    /// answering the name and the placement table it now holds.
    /// Original Image Programs for one forward/backward/optimizer update.
    Train(u64),
    Training(u64),
    CancelTraining(u64),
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
    /// `POST /flush_cache`: the SGLang dialect's cache reset, which the harness posts before
    /// every measured batch.
    FlushCache,
    /// `GET /server_info`: the harness reads `internal_states` from it and fails when the
    /// request itself fails.
    ServerInfo,
    /// Anything else: the owner answers 404 and closes.
    Unknown,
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
        trace_id: Option<u64>,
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

fn instance_id(text: &str) -> Option<u64> {
    ordinal(text.as_bytes()).filter(|id| *id != 0)
}

fn route_of(method: &str, path: &str) -> Option<Route> {
    let Some(control) = path.strip_prefix("/modelos/control/") else {
        return Some(match (method, path) {
            ("POST", "/generate") => Route::Generate(0),
            ("POST", "/modelos_profile/reset" | "/modelos_profile/kernels") => Route::Ack,
            ("POST", "/flush_cache") => Route::FlushCache,
            ("GET", "/modelos_stats") => Route::Stats,
            ("GET", "/server_info") => Route::ServerInfo,
            ("POST", path) => {
                if let Some(id) = path.strip_prefix("/generate/") {
                    return Some(Route::Generate(ordinal(id.as_bytes())?));
                }
                match path.strip_prefix("/modelos_gpu_path/") {
                    Some("auto" | "captured" | "native") => Route::Ack,
                    _ => Route::Unknown,
                }
            }
            _ => Route::Unknown,
        });
    };

    let (verb, operand) = control.split_once('/').unwrap_or((control, ""));
    let explicit = verb.len() != control.len();
    Some(match (method, verb, explicit) {
        ("GET", "native-images", false) => Route::NativeImages,
        ("GET", "stats", false) => Route::ControlStats,
        ("GET", "loads", true) => Route::LoadOperation(instance_id(operand)?),
        ("GET", "state", true) => {
            Route::Lifecycle(Verb::State, lifecycle(operand)?)
        }
        ("GET" | "POST", "class" | "vram-share", true) => {
            let (id, value) = if method == "POST" {
                let (id, value) = operand.split_once('/')?;
                (id, Some(value))
            } else {
                (operand, None)
            };
            let instance = instance_id(id)?;
            if verb == "class" {
                Route::Class {
                    instance,
                    class: match value {
                        Some(name) => Some(crate::engine::policy::schedule::Class::named(name)?),
                        None => None,
                    },
                }
            } else {
                Route::VramShare {
                    instance,
                    bytes: match value {
                        Some(bytes) => Some(ordinal(bytes.as_bytes())?),
                        None => None,
                    },
                }
            }
        }
        ("POST", "copies", true) if operand == "post" => Route::Copy {
            source: None,
            class: None,
            vram_share: None,
        },
        ("POST", "copies", true) if operand.starts_with("post/") => {
            let mut parts = operand[5..].splitn(3, '/');
            let first = parts.next()?;
            let class = parts.next();
            Route::Copy {
                source: if class.is_some() && first == "class" { None } else { Some(instance_id(first)?) },
                class: match class {
                    Some(name) => Some(crate::engine::policy::schedule::Class::named(name)?),
                    None => None,
                },
                vram_share: match parts.next() {
                    Some(bytes) => Some(ordinal(bytes.as_bytes())?),
                    None => None,
                },
            }
        }
        ("POST" | "GET" | "DELETE", "training", true) => {
            let id = instance_id(operand)?;
            match method {
                "POST" => Route::Train(id), "GET" => Route::Training(id),
                _ => Route::CancelTraining(id),
            }
        }
        ("POST", "policy-object", true) => {
            Route::PolicyObject { instance: instance_id(operand)? }
        }
        ("POST", "policy", true) => {
            let (id, name) = operand.split_once('/')?;
            Route::Policy {
                instance: instance_id(id)?,
                policy: crate::engine::Policy::named(name.as_bytes())?,
            }
        }
        ("POST", "park" | "activate" | "prefix-flush" | "load" | "unload" | "prefix-spill", _) => {
            let verb = match verb {
                "park" => Verb::Park,
                "activate" => Verb::Activate,
                "prefix-flush" => Verb::PrefixFlush,
                "load" => Verb::Load,
                "unload" => Verb::Unload,
                _ => Verb::PrefixSpill,
            };
            let name = match (explicit, verb) {
                (true, _) => lifecycle(operand),
                (false, Verb::Park | Verb::Load | Verb::Unload) => Some(Name::First),
                _ => None,
            };
            Route::Lifecycle(verb, name?)
        }
        _ => Route::Unknown,
    })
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
            let route = route_of(method, path).unwrap_or(Route::Unknown);
            let name = match route {
                Route::Lifecycle(_, Name::Key) => {
                    path.rsplit('/').next().unwrap_or_default().as_bytes()
                }
                _ => &[],
            };
            let (mut body, mut deadline, mut interval, mut trace) = (None, None, None, None);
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
                } else if name.eq_ignore_ascii_case("x-modelos-request-id") {
                    &mut trace
                } else {
                    continue;
                };
                *slot = if slot.is_none() && header.value.len() <= 19 {
                    Some(ordinal(header.value))
                } else {
                    Some(None)
                };
            }
            let body = match body
                .unwrap_or(Some(0))
                .and_then(|n| usize::try_from(n).ok())
            {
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
                trace_id: trace.flatten(),
            }
        }
        Ok(httparse::Status::Partial) if have < capacity => Progress::Pending,
        _ => Progress::Invalid,
    }
}

/// The status lines a reply can carry.
pub const OK: &[u8] = b"HTTP/1.1 200 OK\r\n";
pub const NOT_FOUND: &[u8] = b"HTTP/1.1 404 Not Found\r\n";
/// A `/generate` whose KV growth no reclaimable memory could back
/// (`serve::reply`).
pub const INSUFFICIENT_STORAGE: &[u8] = b"HTTP/1.1 507 Insufficient Storage\r\n";
/// A `/generate` its Instance refuses for good, its context exceeded among
/// them (`serve::reply`).
pub const BAD_REQUEST: &[u8] = b"HTTP/1.1 400 Bad Request\r\n";

/// A complete JSON response with its `Content-Length`, under `status`.
pub fn content_length(status: &[u8], value: usize, out: &mut [u8]) -> Option<usize> {
    out.get_mut(..status.len())?.copy_from_slice(status);
    let mut buffer = Buffer { bytes: out, used: status.len() };
    write!(buffer, "Content-Type: application/json\r\nContent-Length: {value}\r\nConnection: keep-alive\r\n\r\n").ok()?;
    Some(buffer.used)
}

/// The SSE response head `/generate` writes once its batch is admitted.
pub const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";

/// The terminal SSE event and the HTTP zero chunk.
pub(crate) const SSE_END: &[u8] = b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";

/// Reserved space before a payload for the longest chunk size and CRLF.
pub const CHUNK_HEAD: usize = 2 * core::mem::size_of::<usize>() + 2;

/// Frame the payload already written at `CHUNK_HEAD`, returning its wire span.
pub fn chunk(payload_bytes: usize, out: &mut [u8]) -> Option<core::ops::Range<usize>> {
    let end = CHUNK_HEAD.checked_add(payload_bytes)?.checked_add(2)?;
    out.get_mut(end - 2..end)?.copy_from_slice(b"\r\n");
    let mut text = [0u8; CHUNK_HEAD];
    let mut head = Buffer { bytes: &mut text, used: 0 };
    write!(head, "{payload_bytes:x}\r\n").ok()?;
    let start = CHUNK_HEAD - head.used;
    out[start..CHUNK_HEAD].copy_from_slice(&head.bytes[..head.used]);
    Some(start..end)
}
