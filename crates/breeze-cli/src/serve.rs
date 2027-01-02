//! Local HTTP/Unix-socket serving behind the `serve` feature.

use std::fs;
use std::io::{self, ErrorKind, Read, Write};
use std::mem;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(test)]
use crate::api::parse_chat_request;
use crate::api::{
    ApiError, ChatRequest, CompletionDiagnostics, MAX_QUEUE, Request, ResponseToolCall, Usage,
    append, from_base64, invalid, left_out, parse_request, response_error, response_failed,
    response_ok, response_stream_headers,
};
use crate::backend::LoadedModel;
use crate::disk_cache::DiskCache;
use crate::generate::{FinishReason, GenerateError, Prompt, StateCursor, TOUCH, Worker};
use crate::messages::Messages;
use crate::muse_backend::{is_muse_model, load_muse};
use crate::muse_gguf::recommended_sampling;
use crate::muse_tokenizer::{MuseTokenizer, ReasoningEffort, ReplyText};
use crate::muse_tools::read_arguments;
use crate::options::parse_size;
use crate::pictures::Picture;
use crate::responses::Responses;
use crate::sampling::{Reply, Sampling};
use crate::sse::ChatCompletions;
use crate::tokenizer::{
    Content, ContentPart, Message, Role, TokenId, ToolCall, Utf8Decoder, encode_chat,
    stop_token_ids,
};
use breeze_models::Model;

#[derive(Debug, PartialEq, Eq)]
pub enum ServeError {
    InvalidConfiguration(String),
    Io(String),
    SocketExists(String),
}

impl std::fmt::Display for ServeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration(detail) => {
                write!(formatter, "invalid server config: {detail}")
            }
            Self::Io(detail) => write!(formatter, "server IO failed: {detail}"),
            Self::SocketExists(detail) => write!(formatter, "socket path exists: {detail}"),
        }
    }
}

impl std::error::Error for ServeError {}

pub enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ResponseToolCall),
}

pub struct Completion {
    pub usage: Usage,
    pub finish_reason: String,
    pub diagnostics: Option<CompletionDiagnostics>,
}

/// What the requests and replies of a route look like.
pub trait Protocol: Sized {
    /// Tells a silent client that its streamed reply is still to come.
    const WAITING: &'static str = ": waiting\n\n";
    fn parse(body: &[u8], model: &str) -> Result<ChatRequest, ApiError>;
    fn new(id: u64, request: &ChatRequest) -> Self;
    /// A part of a streamed reply.
    fn next(&mut self, event: &OutputEvent) -> String;
    /// The end of a streamed reply.
    fn end(&mut self, completion: &Completion) -> String;
    /// The body of a response without a reply.
    fn error(error: &ApiError) -> String;
    /// The end of a streamed reply that failed.
    fn failure(error: &ApiError) -> String;
    /// A reply that is not streamed.
    fn whole(self, events: Vec<OutputEvent>, completion: Completion) -> String;
}

/// Answers the requests of several threads.
pub trait ChatBackend: Send + Sync {
    fn model_id(&self) -> String;

    /// Keeps the memory of the model ready between requests.
    fn touch(&self) {}

    fn generate(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError>;
}

/// Serving host that takes a limited number of requests at the same time.
pub struct ServeWorker {
    backend: Box<dyn ChatBackend>,
    model_id: String,
    active: AtomicUsize,
    /// Set by a panic, which leaves the backend in an unknown state.
    broken: AtomicBool,
    next_id: AtomicU64,
    max_queue: usize,
    shutdown: AtomicBool,
}

impl ServeWorker {
    pub fn with_queue(backend: Box<dyn ChatBackend>, max_queue: usize) -> Self {
        let model_id = backend.model_id();
        Self {
            backend,
            model_id,
            active: AtomicUsize::new(0),
            broken: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            max_queue,
            shutdown: AtomicBool::new(false),
        }
    }

    pub fn active(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    pub fn model_id(&self) -> &str {
        self.model_id.as_str()
    }

    pub fn healthy(&self) -> bool {
        !self.broken.load(Ordering::SeqCst)
    }

    pub fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::SeqCst)
    }

    /// Keeps the model ready for the next request.
    pub fn keep_ready(&self) -> ! {
        loop {
            self.backend.touch();
            thread::sleep(TOUCH);
        }
    }

    pub fn admit(&self) -> Result<Permit<'_>, ApiError> {
        let mut current = self.active.load(Ordering::SeqCst);
        loop {
            if current > self.max_queue {
                return Err(ApiError::new(429, "rate_limit_exceeded", "queue is full"));
            }
            match self.active.compare_exchange(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        if self.shutdown.load(Ordering::SeqCst) {
            self.active.fetch_sub(1, Ordering::SeqCst);
            return Err(ApiError::new(
                503,
                "service_unavailable",
                "server is shutting down",
            ));
        }
        Ok(Permit { worker: self })
    }

    pub fn run(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        self.admit()?.run(request, cancel, emit)
    }
}

pub struct Permit<'a> {
    worker: &'a ServeWorker,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.worker.broken.store(true, Ordering::SeqCst);
        }
        self.worker.active.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Permit<'_> {
    pub fn run(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        if !self.worker.healthy() {
            let message = "an earlier request crashed, restart the server";
            return Err(ApiError::new(500, "internal_error", message));
        }
        self.worker.backend.generate(request, cancel, emit)
    }
}

pub struct ServerConfig {
    pub bind: Option<SocketAddr>,
    pub uds: Option<PathBuf>,
    pub max_queue: usize,
}

impl ServerConfig {
    pub fn tcp(address: SocketAddr) -> Self {
        Self {
            bind: Some(address),
            uds: None,
            max_queue: MAX_QUEUE,
        }
    }

    pub fn uds(path: PathBuf) -> Self {
        Self {
            bind: None,
            uds: Some(path),
            max_queue: MAX_QUEUE,
        }
    }

    pub fn both(address: SocketAddr, path: PathBuf) -> Self {
        Self {
            bind: Some(address),
            uds: Some(path),
            max_queue: MAX_QUEUE,
        }
    }
}

pub struct RunningServer {
    tcp_addr: Option<SocketAddr>,
    uds_path: Option<PathBuf>,
    uds_identity: Option<(u64, u64)>,
    handles: Vec<thread::JoinHandle<()>>,
    worker: &'static ServeWorker,
}

impl RunningServer {
    pub fn tcp_addr(&self) -> Option<SocketAddr> {
        self.tcp_addr
    }

    pub fn uds_path(&self) -> Option<&Path> {
        self.uds_path.as_deref()
    }

    pub fn worker(&self) -> &'static ServeWorker {
        self.worker
    }

    pub fn shutdown(mut self) {
        self.worker.shutdown.store(true, Ordering::SeqCst);
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        while self.worker.active() > 0 {
            thread::sleep(Duration::from_millis(5));
        }
        if let (Some(path), Some((dev, ino))) = (&self.uds_path, self.uds_identity)
            && let Ok(metadata) = fs::symlink_metadata(path)
            && metadata.dev() == dev
            && metadata.ino() == ino
        {
            let _ = fs::remove_file(path);
        }
    }
}

fn read_request(stream: &mut dyn Read) -> Result<Request, ApiError> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = match stream.read(&mut chunk) {
            Ok(read) => read,
            Err(_) => {
                return Err(ApiError::new(400, "invalid_request_error", "read failed"));
            }
        };
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        match parse_request(&buffer) {
            Ok((request, _)) => return Ok(request),
            Err(error) => {
                if error.code != "incomplete_request" {
                    return Err(error);
                }
            }
        }
    }
    if buffer.is_empty() {
        return Err(ApiError::new(400, "invalid_request_error", "empty request"));
    }
    Err(ApiError::new(
        400,
        "incomplete_request",
        "incomplete request",
    ))
}

fn host_is_loopback(value: &str) -> bool {
    let host = if let Some(rest) = value.strip_prefix('[') {
        match rest.split_once(']') {
            Some((host, _)) => host,
            None => return false,
        }
    } else if let Some((host, port)) = value.rsplit_once(':') {
        if port.bytes().all(|byte| byte.is_ascii_digit()) {
            host
        } else {
            value
        }
    } else {
        value
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .map(|address| address.is_loopback())
        .unwrap_or(false)
}

/// The events of a streamed reply.
struct EventStream<S> {
    stream: S,
    headers_sent: bool,
    waiting: &'static str,
}

impl<S: Write> EventStream<S> {
    /// Returns whether the client still listens.
    fn send(&mut self, events: &str) -> bool {
        let mut bytes = Vec::new();
        if !self.headers_sent {
            bytes = response_stream_headers();
            self.headers_sent = true;
        }
        bytes.extend_from_slice(events.as_bytes());
        self.stream.write_all(&bytes).is_ok() && self.stream.flush().is_ok()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect("no thread has failed while writing")
}

/// Returns when the client has closed the connection. Whenever it has been silent for as
/// long as it may take to read a request, a streamed reply goes on with a sign of life,
/// because many clients give up after five minutes without a word.
fn wait_for_close<S: Write>(mut client: impl Read, events: &Mutex<Option<EventStream<S>>>) {
    while matches!(
        io::copy(&mut client, &mut io::sink()),
        Err(error) if error.kind() == ErrorKind::WouldBlock
    ) && lock(events)
        .as_mut()
        .is_none_or(|events| events.send(events.waiting))
    {}
}

fn handle_connection<S: Sync>(
    client: &S,
    shutdown: impl Fn() -> io::Result<()>,
    worker: &ServeWorker,
    tcp: bool,
) where
    for<'a> &'a S: Read + Write,
{
    let mut stream = client;
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => {
            let _ = stream.write_all(&response_error(&error));
            let _ = stream.flush();
            return;
        }
    };
    let cancel = AtomicBool::new(false);
    let events = Mutex::new(None);
    thread::scope(|scope| {
        scope.spawn(|| {
            wait_for_close(client, &events);
            cancel.store(true, Ordering::SeqCst);
        });
        // The reading thread has to end even if the backend panics.
        let _ = catch_unwind(AssertUnwindSafe(|| {
            answer(&request, stream, &events, worker, tcp, &cancel);
        }));
        // On macOS, a read that has just begun may miss this and never return. So shut down
        // both directions. Then the client sees the end and leaves, which ends the read.
        let _ = shutdown();
    });
}

fn answer<S: Write>(
    request: &Request,
    stream: S,
    events: &Mutex<Option<EventStream<S>>>,
    worker: &ServeWorker,
    tcp: bool,
    cancel: &AtomicBool,
) {
    for (name, value) in &request.headers {
        if name == "origin" {
            let error = ApiError::new(
                400,
                "invalid_request_error",
                "cross-origin requests are not allowed",
            );
            return respond(stream, &response_error(&error));
        }
        if tcp && name == "host" && !host_is_loopback(value) {
            let error = ApiError::new(400, "invalid_request_error", "Host must be loopback");
            return respond(stream, &response_error(&error));
        }
    }
    if request.method == "GET" && request.path == "/health" {
        if worker.shutdown.load(Ordering::SeqCst) || !worker.healthy() {
            let error = ApiError::new(503, "service_unavailable", "server is unhealthy");
            return respond(stream, &response_error(&error));
        }
        return respond(
            stream,
            &response_ok("{\"status\":\"ok\"}", "application/json"),
        );
    }
    if request.method == "GET" && request.path == "/v1/models" {
        let mut body = String::from("{\"object\":\"list\",\"data\":[{\"id\":");
        crate::api::push_json_string(worker.model_id(), &mut body);
        body.push_str(",\"object\":\"model\"}]}");
        return respond(stream, &response_ok(&body, "application/json"));
    }
    let (path, _) = request.path.split_once('?').unwrap_or((&request.path, ""));
    match (request.method.as_str(), path) {
        ("POST", "/v1/chat/completions") => {
            reply::<ChatCompletions, S>(request, stream, events, worker, cancel);
        }
        ("POST", "/v1/messages") => {
            reply::<Messages, S>(request, stream, events, worker, cancel);
        }
        ("POST", "/v1/responses") => {
            reply::<Responses, S>(request, stream, events, worker, cancel);
        }
        _ => {
            let error = ApiError::new(404, "not_found", "route not found");
            respond(stream, &response_error(&error));
        }
    }
}

fn check_media_type(request: &Request) -> Result<(), ApiError> {
    let is_json = request.headers.iter().any(|(name, value)| {
        let media = value.split(';').next().unwrap_or_default();
        name == "content-type" && media.trim().eq_ignore_ascii_case("application/json")
    });
    if is_json {
        return Ok(());
    }
    let message = "Content-Type must be application/json";
    Err(ApiError::new(400, "invalid_request_error", message))
}

fn respond(mut stream: impl Write, response: &[u8]) {
    let _ = stream.write_all(response);
    let _ = stream.flush();
}

/// Runs a request and writes the reply.
fn reply<P: Protocol, S: Write>(
    request: &Request,
    stream: S,
    events: &Mutex<Option<EventStream<S>>>,
    worker: &ServeWorker,
    cancel: &AtomicBool,
) {
    let failed = |error: &ApiError| response_failed(error.status, &P::error(error));
    let admitted = check_media_type(request).and_then(|()| {
        let chat = P::parse(&request.body, worker.model_id())?;
        Ok((chat, worker.admit()?))
    });
    let (chat, permit) = match admitted {
        Ok(admitted) => admitted,
        Err(error) => return respond(stream, &failed(&error)),
    };
    let mut protocol = P::new(worker.next_id(), &chat);
    if !chat.stream {
        let mut parts = Vec::new();
        let result = permit.run(&chat, cancel, &mut |event| {
            parts.push(event);
            true
        });
        let response = match result {
            Ok(completion) => response_ok(&protocol.whole(parts, completion), "application/json"),
            Err(error) => failed(&error),
        };
        return respond(stream, &response);
    }
    *lock(events) = Some(EventStream {
        stream,
        headers_sent: false,
        waiting: P::WAITING,
    });
    let result = permit.run(&chat, cancel, &mut |event| {
        let part = protocol.next(&event);
        let mut events = lock(events);
        let listens = events.as_mut().is_some_and(|events| events.send(&part));
        if !listens {
            cancel.store(true, Ordering::SeqCst);
        }
        listens
    });
    let Some(mut events) = lock(events).take() else {
        return;
    };
    match result {
        Ok(completion) => {
            events.send(&protocol.end(&completion));
        }
        Err(_) if cancel.load(Ordering::SeqCst) => {}
        Err(error) if events.headers_sent => {
            events.send(&P::failure(&error));
        }
        Err(error) => respond(events.stream, &failed(&error)),
    }
}

fn handle_tcp(stream: TcpStream, worker: &'static ServeWorker) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    handle_connection(&stream, || stream.shutdown(Shutdown::Both), worker, true);
}

fn handle_uds(stream: UnixStream, worker: &'static ServeWorker) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    handle_connection(&stream, || stream.shutdown(Shutdown::Both), worker, false);
}

pub fn model_id_for_path(path: &Path) -> String {
    if let Some(name) = path.file_name() {
        return name.to_string_lossy().into_owned();
    }
    fs::canonicalize(path)
        .ok()
        .and_then(|canonical| {
            canonical
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn next_temp_dir(parent: &Path) -> PathBuf {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);
    parent.join(format!(
        ".bz-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::SeqCst)
    ))
}

fn check_socket_path(path: &Path) -> Result<(), ServeError> {
    let text = path.to_string_lossy();
    let last = text.rsplit('/').next().unwrap_or("");
    if last.is_empty() || last == "." || last == ".." {
        return Err(ServeError::InvalidConfiguration(String::from(
            "socket path must name a file",
        )));
    }
    std::os::unix::net::SocketAddr::from_pathname(path)
        .map(|_| ())
        .map_err(|error| {
            ServeError::InvalidConfiguration(format!(
                "invalid socket path {}: {error}",
                path.display()
            ))
        })
}

fn socket_parent(path: &Path) -> PathBuf {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn socket_temp_length(path: &Path) -> Result<(), ServeError> {
    check_socket_path(path)?;
    let temp_dir = next_temp_dir(&socket_parent(path));
    if check_socket_path(&temp_dir.join("s")).is_err() {
        return Err(ServeError::InvalidConfiguration(format!(
            "socket parent directory is too long for a private temporary socket (target {})",
            path.display()
        )));
    }
    Ok(())
}

fn clear_stale_uds(path: &Path) -> Result<(), ServeError> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        let stale = metadata.file_type().is_socket()
            && matches!(
                UnixStream::connect(path),
                Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused
            );
        if stale
            && let Ok(current) = fs::symlink_metadata(path)
            && current.dev() == metadata.dev()
            && current.ino() == metadata.ino()
        {
            fs::remove_file(path).map_err(|error| ServeError::Io(error.to_string()))?;
            return Ok(());
        }
        return Err(ServeError::SocketExists(path.display().to_string()));
    }
    Ok(())
}

pub fn start(
    backend: Box<dyn ChatBackend>,
    config: ServerConfig,
) -> Result<RunningServer, ServeError> {
    if config.bind.is_none() && config.uds.is_none() {
        return Err(ServeError::InvalidConfiguration(String::from(
            "no listener configured",
        )));
    }
    if let Some(address) = config.bind
        && !address.ip().is_loopback()
    {
        return Err(ServeError::InvalidConfiguration(String::from(
            "TCP listener must be loopback",
        )));
    }
    if let Some(path) = &config.uds {
        socket_temp_length(path)?;
        clear_stale_uds(path)?;
    }
    let tcp_listener = match config.bind {
        Some(address) => {
            let listener =
                TcpListener::bind(address).map_err(|error| ServeError::Io(error.to_string()))?;
            let bound = listener
                .local_addr()
                .map_err(|error| ServeError::Io(error.to_string()))?;
            listener
                .set_nonblocking(true)
                .map_err(|error| ServeError::Io(error.to_string()))?;
            Some((listener, bound))
        }
        None => None,
    };
    let (uds_listener, uds_identity, uds_path) = match config.uds {
        Some(path) => {
            let temp_dir = next_temp_dir(&socket_parent(&path));
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder
                .create(&temp_dir)
                .map_err(|error| ServeError::Io(error.to_string()))?;
            let temp_socket = temp_dir.join("s");
            let setup = (|| -> Result<(UnixListener, (u64, u64)), ServeError> {
                let listener = UnixListener::bind(&temp_socket)
                    .map_err(|error| ServeError::Io(error.to_string()))?;
                fs::set_permissions(&temp_socket, fs::Permissions::from_mode(0o600))
                    .map_err(|error| ServeError::Io(error.to_string()))?;
                listener
                    .set_nonblocking(true)
                    .map_err(|error| ServeError::Io(error.to_string()))?;
                let metadata = fs::symlink_metadata(&temp_socket)
                    .map_err(|error| ServeError::Io(error.to_string()))?;
                fs::hard_link(&temp_socket, &path).map_err(|error| {
                    if error.kind() == std::io::ErrorKind::AlreadyExists {
                        ServeError::SocketExists(path.display().to_string())
                    } else {
                        ServeError::Io(error.to_string())
                    }
                })?;
                Ok((listener, (metadata.dev(), metadata.ino())))
            })();
            let _ = fs::remove_file(&temp_socket);
            let _ = fs::remove_dir(&temp_dir);
            let (listener, identity) = setup?;
            (Some(listener), Some(identity), Some(path))
        }
        None => (None, None, None),
    };
    let worker: &'static ServeWorker =
        Box::leak(Box::new(ServeWorker::with_queue(backend, config.max_queue)));
    let mut handles = Vec::new();
    let tcp_addr = tcp_listener.as_ref().map(|(_, bound)| *bound);
    if let Some((listener, _)) = tcp_listener {
        handles.push(thread::spawn(move || {
            while !worker.shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if worker.shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        let _ = thread::Builder::new().spawn(move || handle_tcp(stream, worker));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(5)),
                }
            }
        }));
    }
    if let Some(listener) = uds_listener {
        handles.push(thread::spawn(move || {
            while !worker.shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if worker.shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        let _ = thread::Builder::new().spawn(move || handle_uds(stream, worker));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(5)),
                }
            }
        }));
    }
    Ok(RunningServer {
        tcp_addr,
        uds_path,
        uds_identity,
        handles,
        worker,
    })
}

fn invalid_request(error: impl std::fmt::Display) -> ApiError {
    ApiError::new(400, "invalid_request_error", error.to_string())
}

fn read_picture(data: &str, sees: bool) -> Result<Picture, &'static str> {
    if !sees {
        return Err("the model reads text only");
    }
    Picture::read(from_base64(data).ok_or("it is not in base64")?)
}

/// The messages and the pictures in them, for a model that may see pictures.
/// Only the first `whole` messages keep the results of tools.
fn chat_messages(
    request: &ChatRequest,
    sees: bool,
    whole: usize,
) -> Result<(Vec<Message>, Vec<Picture>), ApiError> {
    let mut messages = Vec::with_capacity(request.messages.len());
    let mut pictures = Vec::new();
    for (index, message) in request.messages.iter().enumerate() {
        let (content, shown) = if index >= whole && message.role == "tool" {
            (&left_out("output", "the context is full"), &[][..])
        } else {
            (&message.content, &message.pictures[..])
        };
        let (mut parts, mut text) = (Vec::new(), String::from(content));
        for (data, behind) in shown {
            match read_picture(data, sees) {
                Ok(picture) => {
                    parts.push(ContentPart::Text(mem::take(&mut text)));
                    parts.push(ContentPart::Image(Vec::from(picture.numbers())));
                    pictures.push(picture);
                }
                Err(reason) if request.may_miss_pictures => {
                    append(&mut text, &left_out("image", reason));
                }
                Err(reason) => {
                    let message = format!("a picture cannot be used: {reason}");
                    return Err(invalid("messages", &message));
                }
            }
            append(&mut text, behind);
        }
        parts.push(ContentPart::Text(text));
        let content = Some(Content::Parts(parts));
        messages.push(match (message.role.as_str(), &message.tool_call_id) {
            ("system", _) => Message::new(Role::System, content),
            ("developer", _) => Message::new(Role::Developer, content),
            ("user", _) => Message::new(Role::User, content),
            ("assistant", _) => {
                let mut calls = Vec::with_capacity(message.tool_calls.len());
                for call in &message.tool_calls {
                    let read = ToolCall::new(call.name.as_str(), &call.arguments);
                    calls.push(read.map_err(invalid_request)?.with_id(call.id.as_str()));
                }
                let reply = Message::new(Role::Assistant, content).with_tool_calls(calls);
                match &message.reasoning_content {
                    Some(reasoning) => reply.with_reasoning(reasoning.as_str()),
                    None => reply,
                }
            }
            ("tool", Some(id)) => Message::new(Role::Tool, content).with_tool_call_id(id.as_str()),
            _ => return Err(ApiError::new(400, "invalid_request_error", "invalid role")),
        });
    }
    Ok((messages, pictures))
}

/// How many tokens a summary may need.
const SUMMARY_ROOM: usize = 4096;

/// How many tokens the reply may have.
fn reply_limit(request: &ChatRequest, prompt: usize, context: usize) -> Result<usize, ApiError> {
    let room = context.saturating_sub(prompt);
    if room == 0 {
        let highest = context - 1;
        // Claude Code sums up the conversation after an error with these words.
        let message = format!("prompt is too long: {prompt} tokens > {highest} maximum");
        return Err(ApiError::new(400, "context_length_exceeded", message));
    }
    Ok(match request.max_tokens {
        Some(limit) if request.may_fill_context => limit.min(room),
        Some(limit) => limit,
        None => room,
    })
}

pub struct WorkerBackend {
    worker: Worker<LoadedModel>,
    model_id: String,
}

impl WorkerBackend {
    pub fn new(worker: Worker<LoadedModel>, model_id: String) -> Self {
        Self { worker, model_id }
    }
}

impl ChatBackend for WorkerBackend {
    fn model_id(&self) -> String {
        String::from(self.model_id.as_str())
    }

    fn generate(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        if request.reasoning_effort.is_some() {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "reasoning_effort requires Muse",
            )
            .with_param("reasoning_effort"));
        }
        if !request.tools.is_empty() {
            return Err(invalid_request("tools require Muse").with_param("tools"));
        }
        let (messages, _) = chat_messages(request, false, request.messages.len())?;
        let encoded = encode_chat(&messages, &[])
            .map_err(|error| ApiError::new(400, "invalid_request_error", error.to_string()))?;
        let mut prompt = Vec::with_capacity(encoded.len());
        for token in &encoded {
            prompt.push(token.value());
        }
        let stops: Vec<u32> = stop_token_ids().iter().map(|token| token.value()).collect();
        let max_tokens = reply_limit(request, prompt.len(), self.worker.context())?;
        let mut decoder = Utf8Decoder::new();
        let mut decode_error = None;
        let result = self.worker.run_sampled(
            Prompt::text(&prompt),
            max_tokens,
            &stops,
            Reply::new(&request.sampling(&Sampling::GREEDY)),
            cancel,
            &mut |token| {
                let mut delta = String::new();
                if let Err(error) = decoder.push_token(TokenId::new(token), &mut delta) {
                    decode_error = Some(error);
                    return false;
                }
                delta.is_empty() || emit(OutputEvent::Content(delta))
            },
        );
        if let Some(error) = decode_error {
            return Err(ApiError::new(500, "internal_error", error.to_string()));
        }
        let (generated, timings) = result.map_err(|error| match error {
            GenerateError::Cancelled => ApiError::new(499, "cancelled", "generation cancelled"),
            GenerateError::ContextOverflow => ApiError::new(
                400,
                "context_length_exceeded",
                "request exceeds model context",
            )
            .with_param(request.token_limit_field),
            other => ApiError::new(500, "internal_error", other.to_string()),
        })?;
        let finish_reason = match generated.finish_reason {
            FinishReason::Stop => String::from("stop"),
            FinishReason::Length => String::from("length"),
        };
        if matches!(generated.finish_reason, FinishReason::Stop) {
            decoder
                .finish()
                .map_err(|error| ApiError::new(500, "internal_error", error.to_string()))?;
        }
        let prompt_tokens = prompt.len();
        let completion_tokens = generated.completion_tokens;
        let diagnostics = CompletionDiagnostics {
            cached_prompt_tokens: timings.cached_prompt_tokens,
            prompt_ids: prompt,
            output_ids: generated.tokens,
            prefill_ns: timings.prefill_ns,
            ttft_ns: timings.ttft_ns,
            decode_ns: timings.decode_ns,
            total_ns: timings.total_ns,
        };
        Ok(Completion {
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            finish_reason,
            diagnostics: Some(diagnostics),
        })
    }
}

/// Streaming backend for a loaded Muse Glimmer model.
pub struct MuseBackend<M: Model> {
    worker: Worker<M>,
    /// Whether the model can turn pictures into tokens.
    sees: bool,
    tokenizer: MuseTokenizer,
    model_id: String,
    reasoning_effort: ReasoningEffort,
    sampling: Sampling,
}

impl MuseBackend<breeze_models::muse_glimmer::forward::MuseModel> {
    pub fn new(loaded: crate::muse_backend::LoadedMuse, model_id: String) -> Self {
        Self::new_loaded(loaded.model, loaded.tokenizer, model_id)
    }
}

impl<M: Model> MuseBackend<M>
where
    M::State: StateCursor,
{
    pub fn new_loaded(model: M, tokenizer: MuseTokenizer, model_id: String) -> Self {
        Self {
            worker: Worker::new(model),
            sees: false,
            tokenizer,
            model_id,
            reasoning_effort: ReasoningEffort::default(),
            sampling: Sampling::GREEDY,
        }
    }

    pub fn with_disk_cache(mut self, disk: Option<DiskCache>) -> Self {
        if let Some(disk) = &disk {
            self.tokenizer = self.tokenizer.with_own_texts(disk.own_texts());
        }
        self.worker = self.worker.with_disk_cache(disk);
        self
    }

    /// Set whether the model has an encoder for pictures.
    pub fn with_pictures(mut self, sees: bool) -> Self {
        self.sees = sees;
        self
    }

    /// Set the effort for requests that do not ask for one.
    pub fn with_reasoning_effort(mut self, reasoning_effort: ReasoningEffort) -> Self {
        self.reasoning_effort = reasoning_effort;
        self
    }

    /// Set how to choose tokens for requests that do not say it.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }
}

impl<M: Model + Send> ChatBackend for MuseBackend<M>
where
    M::State: StateCursor + Send,
{
    fn model_id(&self) -> String {
        String::from(self.model_id.as_str())
    }

    fn touch(&self) {
        self.worker.touch();
    }

    fn generate(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        let requested = match &request.reasoning_effort {
            Some(name) => Some(name.parse::<ReasoningEffort>().map_err(|error| {
                ApiError::new(400, "invalid_request_error", error).with_param("reasoning_effort")
            })?),
            None => None,
        };
        let effort = requested.as_ref().unwrap_or(&self.reasoning_effort);
        let mut whole = request.messages.len();
        let (prompt, pictures) = loop {
            let (messages, pictures) = chat_messages(request, self.sees, whole)?;
            let encoded = self
                .tokenizer
                .encode_chat(&messages, &request.tools, true, None, effort)
                .map_err(invalid_request)?;
            let mut prompt: Vec<u32> = encoded.iter().map(|token| token.value()).collect();
            if let Some(name) = &request.tool_choice {
                let call = self.tokenizer.encode_call(name).map_err(invalid_request)?;
                prompt.extend(call.into_iter().flatten());
            }
            if !request.summary {
                break (prompt, pictures);
            }
            let header = self.tokenizer.encode_header("user");
            prompt.extend(header.map_err(invalid_request)?);
            let mut older = request.messages[..whole].iter();
            match older.rposition(|message| message.role == "tool") {
                // The client would ask for the same summary again after an error.
                Some(newest) if prompt.len() + SUMMARY_ROOM > self.worker.context() => {
                    whole = newest;
                }
                _ => break (prompt, pictures),
            }
        };
        let tools = request.callable();
        let starts = tools.map(|tool| self.tokenizer.encode_call(tool.name()));
        let starts = starts.collect::<Result<_, _>>().map_err(invalid_request)?;
        let reply = Reply::with_calls(&request.sampling(&self.sampling), starts);
        let max_tokens = reply_limit(request, prompt.len(), self.worker.context())?;
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let mut calls = 0_usize;
        let result = self.worker.stream_muse(
            &self.tokenizer,
            Prompt {
                ids: &prompt,
                pictures,
            },
            max_tokens,
            reply,
            cancel,
            |text| {
                emit(match text {
                    ReplyText::Reasoning(delta) => OutputEvent::Reasoning(delta),
                    ReplyText::Content(delta) => OutputEvent::Content(delta),
                    ReplyText::Call { .. } if calls > 0 && !request.parallel_tool_calls => {
                        return true;
                    }
                    // The model may repeat a call from earlier in the conversation.
                    ReplyText::Call { body, .. } if request.callable().next().is_none() => {
                        OutputEvent::Content(body)
                    }
                    ReplyText::Call { name, body } => {
                        match read_arguments(request.callable(), &name, &body) {
                            Some((arguments, count)) => {
                                calls += 1;
                                OutputEvent::ToolCall(ResponseToolCall {
                                    id: format!("call_{started:x}_{calls}_{count}"),
                                    name,
                                    arguments,
                                })
                            }
                            None => OutputEvent::Content(body),
                        }
                    }
                })
            },
        );
        let (generated, timings) = result.map_err(|error| match error {
            GenerateError::Cancelled => ApiError::new(499, "cancelled", "generation cancelled"),
            GenerateError::ContextOverflow => ApiError::new(
                400,
                "context_length_exceeded",
                "request exceeds model context",
            )
            .with_param(request.token_limit_field),
            other => ApiError::new(500, "internal_error", other.to_string()),
        })?;
        let finish_reason = String::from(match generated.finish_reason {
            FinishReason::Length => "length",
            FinishReason::Stop if calls > 0 => "tool_calls",
            FinishReason::Stop => "stop",
        });
        let prompt_tokens = prompt.len();
        let completion_tokens = generated.completion_tokens;
        let diagnostics = CompletionDiagnostics {
            cached_prompt_tokens: timings.cached_prompt_tokens,
            prompt_ids: prompt,
            output_ids: generated.tokens,
            prefill_ns: timings.prefill_ns,
            ttft_ns: timings.ttft_ns,
            decode_ns: timings.decode_ns,
            total_ns: timings.total_ns,
        };
        Ok(Completion {
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            finish_reason,
            diagnostics: Some(diagnostics),
        })
    }
}

#[cfg(target_os = "macos")]
fn start_muse_server(
    backend: Box<dyn ChatBackend>,
    bind: Option<std::net::SocketAddr>,
    uds: Option<std::path::PathBuf>,
) -> i32 {
    let config = ServerConfig {
        bind,
        uds,
        max_queue: MAX_QUEUE,
    };
    match start(backend, config) {
        Ok(server) => {
            if let Some(address) = server.tcp_addr() {
                println!("listening on http://{address}");
            }
            if let Some(path) = server.uds_path() {
                println!("listening on unix://{}", path.display());
            }
            server.worker().keep_ready()
        }
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

/// How many tokens of all conversations the sliding layers keep. They only see the end of
/// each one. A disk with room for a whole context returns what they need again.
#[cfg(target_os = "macos")]
fn sliding_tokens(context: usize, disk_limit: Option<u64>) -> usize {
    // What Muse Glimmer 1.5 30B caches for one token.
    const TOKEN_BYTES: u64 = 72 << 10;
    // Nine requests at once need up to 24,192. The rest saves reads from the disk.
    const SLIDING_TOKENS: usize = 32_768;
    if disk_limit.is_some_and(|limit| limit >= context as u64 * TOKEN_BYTES) {
        context.min(SLIDING_TOKENS)
    } else {
        context
    }
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut filtered = Vec::new();
    let mut uds: Option<PathBuf> = None;
    let mut bind: Option<SocketAddr> = None;
    let mut disk_limit = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--uds" => {
                if uds.is_some() {
                    eprintln!("--uds may only be specified once");
                    return 2;
                }
                index += 1;
                let Some(value) = args.get(index) else {
                    eprintln!("--uds requires a path");
                    return 2;
                };
                if value.is_empty() {
                    eprintln!("--uds requires a non-empty path");
                    return 2;
                }
                uds = Some(PathBuf::from(value));
            }
            "--listen" => {
                if bind.is_some() {
                    eprintln!("--listen may only be specified once");
                    return 2;
                }
                index += 1;
                let Some(value) = args.get(index) else {
                    eprintln!("--listen requires an address");
                    return 2;
                };
                match value.parse::<SocketAddr>() {
                    Ok(address) if address.ip().is_loopback() => bind = Some(address),
                    Ok(_) => {
                        eprintln!("--listen address must be loopback");
                        return 2;
                    }
                    Err(_) => {
                        eprintln!("invalid listen address: {value}");
                        return 2;
                    }
                }
            }
            "--disk-cache" => {
                if disk_limit.is_some() {
                    eprintln!("--disk-cache may only be specified once");
                    return 2;
                }
                index += 1;
                let Some(Ok(limit)) = args.get(index).map(|value| parse_size(value)) else {
                    eprintln!("--disk-cache requires a size such as 20G");
                    return 2;
                };
                disk_limit = Some(limit.as_u64());
            }
            other => filtered.push(String::from(other)),
        }
        index += 1;
    }
    if uds.is_none() && bind.is_none() {
        bind = Some(SocketAddr::from(([127, 0, 0, 1], 8080)));
    }
    if filtered
        .iter()
        .any(|argument| argument == "-p" || argument == "--prompt")
    {
        eprintln!("--prompt is not supported by serve");
        return 2;
    }
    if filtered
        .iter()
        .any(|argument| argument == "--max-tokens" || argument.starts_with("--max-tokens="))
    {
        eprintln!("--max-tokens is not supported as a serve default; set it per request");
        return 2;
    }
    let parsed = crate::run::parse_run_arguments(&filtered);
    let arguments = match parsed {
        crate::run::RunParse::Help => {
            println!(
                "Usage: breeze serve MODEL [--listen ADDR] [--uds PATH] [--disk-cache SIZE] [run options]"
            );
            println!(
                "--disk-cache SIZE lets conversations survive a restart. It requires --prefix-cache."
            );
            println!(
                "Unavailable in this build: --idle-evict, --offload-ple, --mtp-depth, --kv q8, tools with Qwen, real-model streaming cancellation"
            );
            println!(
                "Run options: --context N, --prefix-cache (local Muse Metal), --reasoning-effort LEVEL (default of Muse requests), --kv bf16, --profile NAME, --cap SIZE, --max-mem SIZE, --measured-empty-process-peak SIZE, --allow-lossy"
            );
            return 0;
        }
        crate::run::RunParse::Error(error) => {
            eprintln!("{error}");
            return 2;
        }
        crate::run::RunParse::Run(arguments) => arguments,
    };
    if disk_limit.is_some() && !arguments.prefix_cache {
        eprintln!("--disk-cache requires --prefix-cache");
        return 2;
    }
    if let Some(path) = &uds
        && let Err(error) = socket_temp_length(path)
    {
        eprintln!("{error}");
        return 2;
    }
    if let Some(address) = bind
        && let Err(error) = TcpListener::bind(address)
    {
        eprintln!("cannot bind {address}: {error}");
        return 1;
    }
    if let Some(path) = &uds {
        if let Err(error) = clear_stale_uds(path) {
            eprintln!("{error}");
            return 1;
        }
        let parent = socket_parent(path);
        let probe = next_temp_dir(&parent);
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        match builder.create(&probe) {
            Ok(()) => {
                let _ = fs::remove_dir(&probe);
            }
            Err(error) => {
                eprintln!(
                    "socket parent directory is not writable: {} ({error})",
                    parent.display()
                );
                return 1;
            }
        }
    }
    let model_id = model_id_for_path(&arguments.model);
    let muse = match is_muse_model(&arguments.model) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("{error}");
            return 1;
        }
    };
    if arguments.prefix_cache && !(muse && crate::run::muse_metal_enabled()) {
        eprintln!("{}", crate::run::PREFIX_CACHE_ERROR);
        return 2;
    }
    if arguments.reasoning_effort.is_some() && !muse {
        eprintln!("{}", crate::run::REASONING_EFFORT_ERROR);
        return 2;
    }
    let effort = arguments.reasoning_effort.unwrap_or_default();
    let backend: Box<dyn ChatBackend> = if muse {
        let sampling = match recommended_sampling(&arguments.model) {
            Ok(sampling) => sampling,
            Err(error) => {
                eprintln!("{error}");
                return 1;
            }
        };
        #[cfg(target_os = "macos")]
        {
            if crate::run::muse_metal_enabled() {
                let disk = disk_limit.map(|limit| {
                    let directory = crate::muse_cache::cache_directory()
                        .ok_or_else(|| io::Error::other("HOME is not set"))?;
                    DiskCache::new(directory.join("conversations"), &arguments.model, limit)
                });
                let disk = match disk.transpose() {
                    Ok(disk) => disk,
                    Err(error) => {
                        eprintln!("cannot use the disk cache: {error}");
                        return 1;
                    }
                };
                let sliding = sliding_tokens(arguments.context, disk_limit);
                match crate::muse_gpu::load_muse_gpu_with_cache(
                    &arguments.model,
                    arguments.context,
                    arguments.prefix_cache.then_some(sliding),
                ) {
                    Ok(mut loaded) => {
                        let sees = match loaded.model.load_vision(&arguments.model) {
                            Ok(sees) => sees,
                            Err(error) => {
                                eprintln!("cannot load the file for pictures: {error}");
                                return 1;
                            }
                        };
                        return start_muse_server(
                            Box::new(
                                MuseBackend::new_loaded(loaded.model, loaded.tokenizer, model_id)
                                    .with_pictures(sees)
                                    .with_reasoning_effort(effort)
                                    .with_sampling(sampling)
                                    .with_disk_cache(disk),
                            ),
                            bind,
                            uds,
                        );
                    }
                    Err(error)
                        if arguments.prefix_cache
                            || std::env::var("BREEZE_MUSE_BACKEND").ok().as_deref()
                                == Some("metal") =>
                    {
                        eprintln!("{error}");
                        return 1;
                    }
                    Err(error) => eprintln!("Metal failed, running on the CPU instead: {error}"),
                }
            }
        }
        match load_muse(&arguments.model) {
            Ok(loaded) => Box::new(
                MuseBackend::new_loaded(loaded.model, loaded.tokenizer, model_id)
                    .with_reasoning_effort(effort)
                    .with_sampling(sampling),
            ),
            Err(error) => {
                eprintln!("{error}");
                return 1;
            }
        }
    } else {
        let loaded = match crate::backend::load_source_with_budget(
            &arguments.model,
            arguments.context,
            arguments.allow_lossy,
            &arguments.budget,
        ) {
            Ok(loaded) => loaded,
            Err(error) => {
                eprintln!("{error}");
                return 1;
            }
        };
        Box::new(WorkerBackend::new(Worker::new(loaded), model_id))
    };
    let config = ServerConfig {
        bind,
        uds,
        max_queue: MAX_QUEUE,
    };
    match start(backend, config) {
        Ok(server) => {
            if let Some(address) = server.tcp_addr() {
                println!("listening on http://{address}");
            }
            if let Some(path) = server.uds_path() {
                println!("listening on unix://{}", path.display());
            }
            loop {
                thread::park();
            }
        }
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_sliding_layers_forget_if_the_disk_can_keep_a_whole_context() {
    const G: u64 = 1 << 30;
    for (context, disk_limit, tokens) in [
        (131_072, Some(20 * G), 32_768),
        (131_072, Some(9 * G), 32_768),
        (131_072, Some(9 * G - 1), 131_072),
        (131_072, None, 131_072),
        (16_384, Some(20 * G), 16_384),
    ] {
        let actual = sliding_tokens(context, disk_limit);
        assert_eq!(actual, tokens, "{context} {disk_limit:?}");
    }
}

#[test]
fn muse_reports_its_reasoning_and_reads_that_of_earlier_replies() {
    let body = br#"{"model":"muse","breeze_diagnostics":true,"messages":[
        {"role":"user","content":"a"},
        {"role":"assistant","content":"a","reasoning_content":"aaa"},
        {"role":"user","content":"a"}
    ]}"#;
    let request = parse_chat_request(body, "muse").unwrap();
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| crate::muse_tokenizer::REPLY.into()),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let (mut reasoning, mut content) = (String::new(), String::new());
    let completion = backend
        .generate(&request, &AtomicBool::new(false), &mut |event| {
            match event {
                OutputEvent::Reasoning(delta) => reasoning.push_str(&delta),
                OutputEvent::Content(delta) => content.push_str(&delta),
                OutputEvent::ToolCall(_) => unreachable!(),
            }
            true
        })
        .unwrap();
    assert_eq!((reasoning.as_str(), content.as_str()), ("aa", "あa"));
    let prompt = completion.diagnostics.unwrap().prompt_ids;
    let earlier = [200_023, 0, 0, 0, 200_007];
    assert!(prompt.windows(5).any(|ids| ids == earlier));
}

#[cfg(test)]
fn ask(backend: &dyn ChatBackend, messages: &str) -> CompletionDiagnostics {
    let head = r#"{"model":"muse","breeze_diagnostics":true,"messages":"#;
    let body = format!("{head}[{messages}]}}");
    let request = parse_chat_request(body.as_bytes(), "muse").unwrap();
    let completion = backend.generate(&request, &AtomicBool::new(false), &mut |_| true);
    completion.unwrap().diagnostics.unwrap()
}

#[test]
fn a_follow_up_finds_what_muse_split_unlike_the_tokenizer() {
    // Token 4 ends inside a character, so the tokenizer never chooses it.
    let reply = [
        6, 200_023, 4, 2, 3, 200_007, 200_022, 5, 8, 200_023, 4, 2, 3, 0,
    ];
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(move |_: &[u32], _| Vec::from(reply)),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    // The question is the same text as the reasoning, but it keeps the usual tokens.
    let question = r#"{"role":"user","content":"aあ"}"#;
    let first = ask(&backend, question);
    let answer = r#"{"role":"assistant","reasoning_content":"aあ","content":"aあa"}"#;
    let second = ask(&backend, &format!("{question},{answer},{question}"));
    let end = first.prompt_ids.len() + reply.len();
    assert_eq!(second.cached_prompt_tokens, end);
}

#[test]
fn a_question_shows_its_pictures_only_to_a_model_that_sees() {
    let look = |sees: bool, data: &str| {
        let address = format!(r#"{{"url":"data:image/png;base64,{data}"}}"#);
        let picture = format!(r#"{{"type":"image_url","image_url":{address}}}"#);
        let text = r#"{"type":"text","text":"a"}"#;
        let message = format!(r#"{{"role":"user","content":[{text},{picture},{text}]}}"#);
        let body = format!(r#"{{"model":"muse","messages":[{message}]}}"#);
        let request = parse_chat_request(body.as_bytes(), "muse").unwrap();
        let backend = MuseBackend::new_loaded(
            crate::generate::ScriptedModel::new(|_: &[u32], _| crate::muse_tokenizer::REPLY.into()),
            crate::muse_tokenizer::reply_tokenizer(),
            String::from("muse"),
        );
        let backend = backend.with_pictures(sees);
        let completion = backend.generate(&request, &AtomicBool::new(false), &mut |_| true)?;
        Ok::<_, ApiError>(completion.diagnostics.unwrap().prompt_ids)
    };
    let data = include_str!("../../../fixtures/pictures/post.png.base64");
    let file = include_bytes!("../../../fixtures/pictures/post.png");
    let picture = Picture::read(Vec::from(file)).unwrap();
    let (before, behind) = ([200_023, 0, 200_080], [200_081, 0, 200_008]);
    let shown = [&before[..], picture.numbers(), &behind].concat();
    let prompt = look(true, data).unwrap();
    assert!(prompt.windows(shown.len()).any(|ids| ids == shown));
    for (sees, data, reason) in [
        (false, data, "the model reads text only"),
        (true, "?", "it is not in base64"),
        (true, "Zm9v", "it is neither PNG nor JPEG"),
    ] {
        let error = look(sees, data).unwrap_err();
        assert_eq!(
            (error.status, error.param.as_deref()),
            (400, Some("messages"))
        );
        assert_eq!(error.message, format!("a picture cannot be used: {reason}"));
    }
}

/// Every request repeats the conversation, so an error would end it.
#[test]
fn agents_go_on_without_a_picture_that_cannot_be_used() {
    let data = include_str!("../../../fixtures/pictures/post.png.base64");
    let message = |blocks: &str| format!(r#"[{{"role":"user","content":[{blocks}]}}]"#);
    let messages = |sees: bool, data: &str| {
        let picture = format!(r#"{{"type":"image","source":{{"type":"base64","data":"{data}"}}}}"#);
        let text = |text: &str| format!(r#"{{"type":"text","text":"{text}"}}"#);
        let blocks = message(&[&text("a"), &*picture, &text("b"), &picture].join(","));
        let body = format!(r#"{{"model":"muse","messages":{blocks}}}"#);
        let claude = Messages::parse(body.as_bytes(), "").unwrap();
        let picture = format!(r#"{{"type":"input_image","image_url":"data:,{data}"}}"#);
        let text = |text: &str| format!(r#"{{"type":"input_text","text":"{text}"}}"#);
        let parts = message(&[&text("a"), &*picture, &text("b"), &picture].join(","));
        let body = format!(r#"{{"model":"muse","input":{parts}}}"#);
        let codex = Responses::parse(body.as_bytes(), "").unwrap();
        [claude, codex].map(|request| chat_messages(&request, sees, 1).unwrap())
    };
    for (messages, pictures) in messages(true, data) {
        assert!(messages[0].content_text().is_err());
        assert_eq!(pictures.len(), 2);
    }
    for (sees, data, reason) in [
        (false, data, "the model reads text only"),
        (true, "https://example.com/a.png", "it is not in base64"),
        (true, "Zm9v", "it is neither PNG nor JPEG"),
    ] {
        let note = format!("[image left out: {reason}]");
        let expected = format!("a\n\n{note}\n\nb\n\n{note}");
        for (messages, pictures) in messages(sees, data) {
            assert_eq!(messages[0].content_text().unwrap(), [&expected]);
            assert!(pictures.is_empty());
        }
    }
}

#[test]
fn a_restarted_server_takes_conversations_from_the_disk() {
    let name = format!("breeze-serve-disk-{}", std::process::id());
    let directory = std::env::temp_dir().join(name);
    let model_files = directory.join("model");
    fs::create_dir_all(&model_files).unwrap();
    // The first reply is shorter than a file, but Muse splits it unlike the tokenizer.
    let reply = |prompt: &[u32], _| {
        let first = !prompt.contains(&4);
        let (reasoning, length) = if first {
            (&[4, 2, 3][..], 1)
        } else {
            (&[0][..], 600)
        };
        let header = [200_007, 200_022, 5, 8, 200_023];
        [&[6, 200_023], reasoning, &header, &vec![0; length]].concat()
    };
    let serve = || {
        let disk = DiskCache::new(directory.join("conversations"), &model_files, 1 << 20);
        let backend = MuseBackend::new_loaded(
            crate::generate::ScriptedModel::new(reply),
            crate::muse_tokenizer::reply_tokenizer(),
            String::from("muse"),
        );
        backend.with_disk_cache(Some(disk.unwrap()))
    };
    let question = r#"{"role":"user","content":"a"}"#;
    let first = r#"{"role":"assistant","reasoning_content":"aあ","content":"a"}"#;
    let second = format!("{question},{first},{question}");
    let text = "a".repeat(600);
    let answer = format!(r#"{{"role":"assistant","reasoning_content":"a","content":"{text}"}}"#);
    let third = format!("{second},{answer},{question}");
    let backend = serve();
    ask(&backend, question);
    ask(&backend, &second);
    assert_eq!(ask(&serve(), &third).cached_prompt_tokens, 512);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn only_a_streamed_reply_begins_before_its_first_token() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| {
            thread::sleep(Duration::from_millis(100));
            crate::muse_tokenizer::REPLY.into()
        }),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let worker = ServeWorker::with_queue(Box::new(backend), 0);
    let messages = r#""messages":[{"role":"user","content":"a"}]"#;
    // Codex does not count comments as a sign of life.
    let event = "\nevent: response.in_progress\ndata: {\"type\":\"response.in_progress\"}\n\n";
    for (route, input, stream, waiting, end) in [
        (
            "chat/completions",
            messages,
            true,
            "\n: waiting\n\n",
            "\ndata: [DONE]\n\n",
        ),
        ("chat/completions", messages, false, "waiting", "[DONE]"),
        (
            "responses",
            r#""input":"a""#,
            true,
            event,
            "\nevent: response.completed\n",
        ),
        ("responses", r#""input":"a""#, false, "in_progress", "event"),
    ] {
        let (mut client, server) = UnixStream::pair().unwrap();
        let limit = Some(Duration::from_millis(5));
        server.set_read_timeout(limit).unwrap();
        let body = format!(r#"{{"model":"muse","stream":{stream},{input}}}"#);
        let head = format!("POST /v1/{route} HTTP/1.1\r\nContent-Type: application/json");
        let length = body.len();
        write!(client, "{head}\r\nContent-Length: {length}\r\n\r\n{body}").unwrap();
        handle_connection(&server, || server.shutdown(Shutdown::Both), &worker, false);
        drop(server);
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(reply.contains(waiting), stream, "{reply}");
        assert_eq!(reply.contains(end), stream, "{reply}");
    }
}

#[test]
fn a_client_that_does_not_read_has_left() {
    let (client, server) = UnixStream::pair().unwrap();
    let limit = Some(Duration::from_millis(5));
    server.set_read_timeout(limit).unwrap();
    server.set_write_timeout(limit).unwrap();
    while (&server).write(&[0; 1024]).is_ok() {}
    let events = Mutex::new(Some(EventStream {
        stream: &server,
        headers_sent: false,
        waiting: ": waiting\n\n",
    }));
    thread::scope(|scope| {
        let waiting = scope.spawn(|| wait_for_close(&server, &events));
        thread::sleep(Duration::from_millis(200));
        let left = waiting.is_finished();
        drop(client);
        assert!(left);
    });
}

#[test]
fn a_reply_ends_when_its_client_takes_no_more_tokens() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| crate::muse_tokenizer::REPLY.into()),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let worker = ServeWorker::with_queue(Box::new(backend), 0);
    let body = r#"{"model":"muse","stream":true,"messages":[{"role":"user","content":"a"}]}"#;
    let request = Request {
        method: String::from("POST"),
        path: String::from("/v1/chat/completions"),
        headers: vec![(
            String::from("content-type"),
            String::from("application/json"),
        )],
        body: body.into(),
    };
    let (client, cancel): (&mut [u8], _) = (&mut [], AtomicBool::new(false));
    answer(&request, client, &Mutex::new(None), &worker, false, &cancel);
    assert!(cancel.load(Ordering::SeqCst));
}

#[test]
fn requests_choose_how_long_muse_reasons() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| crate::muse_tokenizer::REPLY.into()),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    )
    .with_reasoning_effort(ReasoningEffort::Low);
    let is_strong = |field: &str| {
        let body =
            format!(r#"{{"model":"muse"{field},"messages":[{{"role":"user","content":"a"}}]}}"#);
        let request = parse_chat_request(body.as_bytes(), "muse").unwrap();
        let completion = backend.generate(&request, &AtomicBool::new(false), &mut |_| true)?;
        let prompt = completion.diagnostics.unwrap().prompt_ids;
        Ok::<bool, ApiError>(prompt.contains(&crate::muse_tokenizer::STRENGTH_512))
    };
    assert_eq!(is_strong(""), Ok(false));
    assert_eq!(is_strong(r#","reasoning_effort":"xhigh""#), Ok(true));
    let error = is_strong(r#","reasoning_effort":"max""#).unwrap_err();
    assert_eq!(error.status, 400);
    assert_eq!(error.param.as_deref(), Some("reasoning_effort"));
}

#[test]
fn replies_without_a_limit_may_fill_the_context() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| {
            let mut reply = vec![8, 200_023];
            reply.resize(9000, 0);
            reply
        }),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let reply = |content: &str| {
        let body =
            format!(r#"{{"model":"muse","messages":[{{"role":"user","content":"{content}"}}]}}"#);
        let request = parse_chat_request(body.as_bytes(), "muse").unwrap();
        backend.generate(&request, &AtomicBool::new(false), &mut |_| true)
    };
    let completion = reply("a").unwrap();
    assert_eq!(completion.finish_reason, "length");
    assert_eq!(completion.usage.total_tokens, 8192);
    let Err(error) = reply(&"a".repeat(9000)) else {
        panic!("the prompt does not fit");
    };
    assert_eq!(error.code, "context_length_exceeded");
}

#[test]
fn a_limit_of_the_messages_api_may_be_more_than_what_fits() {
    let model = crate::generate::ScriptedModel::new(|_: &[u32], _| {
        let mut reply = vec![8, 200_023];
        reply.resize(9000, 0);
        reply
    });
    let tokenizer = crate::muse_tokenizer::reply_tokenizer();
    let backend = MuseBackend::new_loaded(model, tokenizer, String::from("muse"));
    let reply = |content: &str, limit| {
        let body = format!(
            r#"{{"model":"any","max_tokens":{limit},"messages":[{{"role":"user","content":"{content}"}}]}}"#
        );
        let request = crate::messages::parse_messages_request(body.as_bytes()).unwrap();
        backend.generate(&request, &AtomicBool::new(false), &mut |_| true)
    };
    assert_eq!(reply("a", 9000).unwrap().usage.total_tokens, 8192);
    assert_eq!(reply("a", 5).unwrap().usage.completion_tokens, 5);
    let Err(error) = reply(&"a".repeat(9000), 9000) else {
        panic!("the prompt does not fit");
    };
    assert_eq!((error.status, error.param.as_deref()), (400, None));
    let words = error.message.strip_prefix("prompt is too long: ").unwrap();
    let (tokens, limit) = words.split_once(" tokens > ").unwrap();
    assert!((9000..10_000).contains(&tokens.parse().unwrap()));
    assert_eq!(limit, "8191 maximum");
}

#[cfg(test)]
fn tool_reply(
    fields: &str,
    reply: &'static [u32],
) -> Result<(Completion, String, Vec<ResponseToolCall>), ApiError> {
    let body = format!(
        r#"{{"model":"muse","breeze_diagnostics":true,"tools":[{{"type":"function","function":{{"name":"now"}}}}]{fields},"messages":[
            {{"role":"user","content":"a"}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"now","arguments":""}}}}]}},
            {{"role":"tool","tool_call_id":"call_1","content":"a"}}
        ]}}"#
    );
    let request = parse_chat_request(body.as_bytes(), "muse").unwrap();
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| Vec::from(reply)),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let (mut content, mut calls) = (String::new(), Vec::new());
    let completion = backend.generate(&request, &AtomicBool::new(false), &mut |event| {
        match event {
            OutputEvent::Content(delta) => content.push_str(&delta),
            OutputEvent::ToolCall(call) => calls.push(call),
            OutputEvent::Reasoning(_) => unreachable!(),
        }
        true
    })?;
    Ok((completion, content, calls))
}

/// Tells the client that it looks up "a" and calls the function twice. The second call would
/// begin with the token that ended its header.
#[cfg(test)]
const CALLS: [u32; 17] = [
    7, 200_023, 0, 200_007, 200_022, 5, 10, 200_023, 11, 12, 200_007, 200_022, 5, 10, 200_023,
    200_023, 12,
];

#[test]
fn muse_calls_the_tools_of_the_client() {
    let (completion, content, calls) = tool_reply("", &CALLS).unwrap();
    assert_eq!(content, "a");
    assert_eq!(completion.finish_reason, "tool_calls");
    for call in &calls {
        assert_eq!((call.name.as_str(), call.arguments.as_str()), ("now", "{}"));
    }
    assert_eq!(calls.len(), 2);
    assert!(calls[0].id.ends_with("_1_0") && calls[1].id.ends_with("_2_0"));
    let (_, _, calls) = tool_reply(r#","parallel_tool_calls":false"#, &CALLS).unwrap();
    assert_eq!(calls.len(), 1);
    let prompt = completion.diagnostics.unwrap().prompt_ids;
    assert!(
        prompt
            .windows(5)
            .any(|ids| ids == [10, 200_023, 11, 12, 200_008])
    );
}

#[test]
fn a_reply_that_is_cut_or_calls_nothing_ends_without_calls() {
    let (completion, content, calls) = tool_reply(r#","max_tokens":9"#, &CALLS).unwrap();
    assert_eq!((content.as_str(), calls.len()), ("a", 0));
    assert_eq!(completion.finish_reason, "length");
    let (completion, content, calls) = tool_reply("", &[10, 200_023, 11, 0]).unwrap();
    assert!(
        content.ends_with("\n<atem:invoke name=\"now\">\na"),
        "{content}"
    );
    assert_eq!(calls.len(), 0);
    assert_eq!(completion.finish_reason, "stop");
}

#[test]
fn a_call_without_any_tools_is_sent_as_text() {
    let reply = tool_reply(r#","tool_choice":"none""#, &[10, 200_023, 11, 12]);
    let (completion, content, calls) = reply.unwrap();
    assert!(content.contains("<atem:invoke name=\"now\">"), "{content}");
    assert_eq!(calls.len(), 0);
    assert_eq!(completion.finish_reason, "stop");
}

#[test]
fn a_reply_that_ends_at_its_limit_keeps_a_complete_call() {
    let (completion, _, calls) = tool_reply(r#","max_tokens":11"#, &CALLS).unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(completion.finish_reason, "length");
}

#[test]
fn a_reply_starts_inside_the_call_that_the_client_chose() {
    let choice = r#","tool_choice":{"type":"function","function":{"name":"now"}}"#;
    let (completion, _, calls) = tool_reply(choice, &[12]).unwrap();
    assert_eq!((calls.len(), calls[0].name.as_str()), (1, "now"));
    assert!(
        completion
            .diagnostics
            .unwrap()
            .prompt_ids
            .ends_with(&[10, 200_023, 11])
    );
}

/// Codex would lose the conversation if it got something else.
#[test]
fn a_summary_can_only_be_a_text() {
    let body = br#"{"model":"any","input":[{"type":"compaction_trigger"}],
        "tools":[{"type":"function","name":"now","parameters":{}}]}"#;
    let request = crate::responses::parse_responses_request(body).unwrap();
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| vec![0]),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let mut texts = Vec::new();
    let completion = backend.generate(&request, &AtomicBool::new(false), &mut |event| {
        texts.push(event);
        true
    });
    assert!(matches!(&texts[..], [OutputEvent::Content(text)] if text == "a"));
    let prompt = completion.unwrap().diagnostics.unwrap().prompt_ids;
    assert!(prompt.ends_with(&[8, 200_023]));
}

#[test]
fn a_result_that_is_left_out_takes_its_pictures_along() {
    let data = include_str!("../../../fixtures/pictures/post.png.base64");
    let result = |id: &str| {
        format!(
            r#"{{"type":"function_call","name":"now","call_id":"{id}","arguments":"{{}}"}},
            {{"type":"function_call_output","call_id":"{id}","output":[
                {{"type":"input_image","image_url":"data:,{data}"}}
            ]}}"#
        )
    };
    let body = format!(
        r#"{{"model":"any","input":[{},{}]}}"#,
        result("1"),
        result("2")
    );
    let request = Responses::parse(body.as_bytes(), "").unwrap();
    let (messages, pictures) = chat_messages(&request, true, 2).unwrap();
    assert_eq!((messages.len(), pictures.len()), (4, 1));
    assert!(messages[1].content_text().is_err());
    let note = "[output left out: the context is full]";
    assert_eq!(messages[3].content_text().unwrap(), [note]);
}

/// Codex sends the same request with each question until it gets a summary.
#[test]
fn the_newest_results_make_room_for_a_summary() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| vec![0]),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let ask = |results: &[usize], last: &str| {
        let mut input = String::from(r#"{"role":"user","content":"a"}"#);
        for (id, length) in results.iter().enumerate() {
            let text = "a".repeat(*length);
            input += &format!(
                r#",{{"type":"function_call","name":"now","call_id":"{id}","arguments":"{{}}"}},
                {{"type":"function_call_output","call_id":"{id}","output":"{text}"}}"#
            );
        }
        let body = format!(r#"{{"model":"any","input":[{input},{last}]}}"#);
        let request = crate::responses::parse_responses_request(body.as_bytes()).unwrap();
        let completion = backend.generate(&request, &AtomicBool::new(false), &mut |_| true)?;
        Ok::<_, ApiError>(completion.diagnostics.unwrap())
    };
    let question = r#"{"role":"user","content":"a"}"#;
    let trigger = r#"{"type":"compaction_trigger"}"#;
    // The note in the place of a result has no tokens in this vocabulary.
    let sum_up = |results: &[usize]| ask(results, trigger).unwrap().prompt_ids.len();
    let (most, rest) = (8192 - SUMMARY_ROOM, sum_up(&[0, 0]));
    let room = most - rest;
    assert_eq!(sum_up(&[room - 9, 9]), most);
    assert_eq!(sum_up(&[room - 9, 10]), most - 9);
    assert_eq!(sum_up(&[room + 1, 9]), rest);

    let before = ask(&[1000], question).unwrap().prompt_ids;
    let summary = ask(&[1000, 9000], trigger).unwrap();
    let same = before.iter().zip(&summary.prompt_ids);
    let same = same.take_while(|(before, now)| before == now).count();
    assert!(same > 1000);
    assert_eq!(summary.cached_prompt_tokens, same);

    let paste = |length: usize| {
        let text = "a".repeat(length);
        format!(r#"{{"role":"user","content":"{text}"}},{trigger}"#)
    };
    let [all, rest] = [[9, 9], [0, 0]].map(|results| ask(&results, &paste(5000)).unwrap());
    assert_eq!(all.prompt_ids, rest.prompt_ids);
    for (results, last) in [(&[0, 9000], question), (&[0, 0], &paste(9000))] {
        let error = ask(results, last).err().unwrap();
        assert_eq!(error.code, "context_length_exceeded");
    }
}

#[test]
fn a_call_of_a_tool_that_was_loaded_later_has_the_declared_types() {
    let body = br#"{"model":"any","messages":[{"role":"user","content":"a"}],"tools":[{
        "name":"now","input_schema":{"properties":{"at":{"type":"string"}}},"defer_loading":true
    }]}"#;
    let request = crate::messages::parse_messages_request(body).unwrap();
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| vec![10, 200_023, 200_023, 13]),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let mut calls = Vec::new();
    let completion = backend.generate(&request, &AtomicBool::new(false), &mut |event| {
        if let OutputEvent::ToolCall(call) = event {
            calls.push(call);
        }
        true
    });
    assert_eq!(completion.unwrap().finish_reason, "tool_calls");
    assert_eq!(
        (calls.len(), calls[0].arguments.as_str()),
        (1, r#"{"at": "7"}"#)
    );
    assert!(calls[0].id.ends_with("_1_1"));
}

#[test]
fn quick_replies_always_end() {
    let backend = MuseBackend::new_loaded(
        crate::generate::ScriptedModel::new(|_: &[u32], _| Vec::new()),
        crate::muse_tokenizer::reply_tokenizer(),
        String::from("muse"),
    );
    let worker: &'static ServeWorker =
        Box::leak(Box::new(ServeWorker::with_queue(Box::new(backend), 0)));
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(move || {
                for _ in 0..500 {
                    let (server, mut client) = UnixStream::pair().unwrap();
                    let limit = Some(Duration::from_secs(5));
                    client.set_read_timeout(limit).unwrap();
                    client.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
                    thread::spawn(move || handle_uds(server, worker));
                    client.read_to_end(&mut Vec::new()).unwrap();
                }
            });
        }
    });
}
