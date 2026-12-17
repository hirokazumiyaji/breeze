//! Fenced queue leases and completion tickets.

use std::sync::{Mutex, MutexGuard};

use crate::MetalError;

/// Backend operations needed by the platform-independent queue.
pub trait Backend {
    type Buffer;
    type Completion;

    fn submit_copy(
        &self,
        input: &Self::Buffer,
        output: &Self::Buffer,
        elements: u32,
    ) -> Result<Self::Completion, MetalError>;

    fn wait(&self, completion: &Self::Completion) -> Result<(), MetalError>;

    fn try_complete(&self, completion: &Self::Completion) -> bool;

    /// Submit a matrix-vector dispatch. Backends that do not implement tensor
    /// work reject the dispatch without consuming its buffers.
    fn submit_gemv(
        &self,
        _weights: &Self::Buffer,
        _input: &Self::Buffer,
        _output: &Self::Buffer,
        _params: &Self::Buffer,
        _dispatch: &GemvDispatch,
    ) -> Result<Self::Completion, MetalError> {
        Err(MetalError::UnknownPipeline)
    }
}

/// Matrix encoding used by a GEMV dispatch.
#[derive(Debug, PartialEq, Eq)]
pub enum GemvEncoding {
    Bf16,
    Affine2,
    Affine3,
    Affine4,
    Affine6,
}

impl GemvEncoding {
    /// Bits per affine code, or zero for BF16.
    pub const fn bits(&self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Affine2 => 2,
            Self::Affine3 => 3,
            Self::Affine4 => 4,
            Self::Affine6 => 6,
        }
    }
}

/// Constant parameters passed to the GEMV pipeline.
#[derive(Debug, PartialEq, Eq)]
pub struct GemvDispatch {
    pub rows: u32,
    pub columns: u32,
    pub row_stride: u32,
    pub group: u32,
    pub encoding: GemvEncoding,
}

/// One tiled GEMV request. All buffers stay owned by the queue until its
/// completion ticket is retired.
pub struct GemvBatch<B: Backend> {
    pub weights: B::Buffer,
    pub input: B::Buffer,
    pub output: B::Buffer,
    pub params: B::Buffer,
    pub dispatch: GemvDispatch,
}

/// Buffer leases returned when a GEMV ticket completes.
pub struct GemvLeases<B: Backend> {
    pub weights: B::Buffer,
    pub input: B::Buffer,
    pub output: B::Buffer,
    pub params: B::Buffer,
}

/// One copy request. Buffers move into the queue until completion.
pub struct Batch<B: Backend> {
    pub pipeline: &'static str,
    pub input: B::Buffer,
    pub output: B::Buffer,
    pub elements: u32,
}

impl<B: Backend> Batch<B> {
    /// Construct a copy batch.
    pub fn new(pipeline: &'static str, input: B::Buffer, output: B::Buffer, elements: u32) -> Self {
        Self {
            pipeline,
            input,
            output,
            elements,
        }
    }
}

pub(crate) fn valid_gemv_dispatch(dispatch: &GemvDispatch) -> bool {
    if dispatch.rows == 0 || dispatch.columns == 0 || dispatch.row_stride == 0 {
        return false;
    }
    match dispatch.encoding {
        GemvEncoding::Bf16 => {
            let minimum = u64::from(dispatch.columns) * 2;
            dispatch.row_stride % 2 == 0 && minimum <= u64::from(dispatch.row_stride)
        }
        GemvEncoding::Affine2
        | GemvEncoding::Affine3
        | GemvEncoding::Affine4
        | GemvEncoding::Affine6 => {
            if dispatch.group != 32 && dispatch.group != 64 {
                return false;
            }
            let group = u64::from(dispatch.group);
            let bits = u64::from(dispatch.encoding.bits());
            let groups = u64::from(dispatch.columns).div_ceil(group);
            let group_bytes = 4 + group * bits / 8;
            let minimum = groups * group_bytes;
            dispatch.row_stride % 4 == 0 && minimum <= u64::from(dispatch.row_stride)
        }
    }
}

struct Pending<B: Backend> {
    id: u64,
    completion: B::Completion,
    weights: Option<B::Buffer>,
    input: Option<B::Buffer>,
    output: Option<B::Buffer>,
    params: Option<B::Buffer>,
    live: bool,
}

struct State<B: Backend> {
    pending: Vec<Pending<B>>,
    next_id: u64,
}

struct ReturnedLeases<B: Backend> {
    input: Option<B::Buffer>,
    output: Option<B::Buffer>,
}

/// Queue that owns submitted leases until completion.
pub struct Queue<B: Backend> {
    backend: B,
    state: Mutex<State<B>>,
}

impl<B: Backend> Queue<B> {
    /// Create a queue around a backend.
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            state: Mutex::new(State {
                pending: Vec::new(),
                next_id: 1,
            }),
        }
    }

    /// Borrow the backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    fn lock(&self) -> Result<MutexGuard<'_, State<B>>, MetalError> {
        self.state
            .lock()
            .map_err(|_| MetalError::Backend(String::from("queue lock poisoned")))
    }

    /// Submit one copy batch and retain its leases in a pending ticket.
    pub fn submit<'a>(&'a self, batch: Batch<B>) -> Result<Ticket<'a, B>, MetalError> {
        if batch.pipeline.is_empty() {
            return Err(MetalError::MissingPipeline);
        }
        if batch.pipeline != "copy" {
            return Err(MetalError::UnknownPipeline);
        }
        if batch.elements == 0 {
            return Err(MetalError::InvalidDispatch);
        }
        let mut state = self.lock()?;
        let id = state.next_id;
        let next_id = id
            .checked_add(1)
            .ok_or_else(|| MetalError::Backend(String::from("ticket counter overflow")))?;
        let completion = self
            .backend
            .submit_copy(&batch.input, &batch.output, batch.elements)?;
        state.next_id = next_id;
        state.pending.push(Pending {
            id,
            completion,
            weights: None,
            input: Some(batch.input),
            output: Some(batch.output),
            params: None,
            live: true,
        });
        Ok(Ticket {
            queue: self,
            id,
            consumed: false,
        })
    }

    /// Submit one tiled GEMV batch and retain all four buffer leases.
    pub fn submit_gemv<'a>(&'a self, batch: GemvBatch<B>) -> Result<GemvTicket<'a, B>, MetalError> {
        self.submit_gemv_recover(batch)
            .map_err(|(error, _batch)| error)
    }

    pub(crate) fn submit_gemv_recover<'a>(
        &'a self,
        batch: GemvBatch<B>,
    ) -> Result<GemvTicket<'a, B>, (MetalError, GemvBatch<B>)> {
        if !valid_gemv_dispatch(&batch.dispatch) {
            return Err((MetalError::InvalidDispatch, batch));
        }
        let mut state = match self.lock() {
            Ok(state) => state,
            Err(error) => return Err((error, batch)),
        };
        let id = state.next_id;
        let next_id = match id
            .checked_add(1)
            .ok_or_else(|| MetalError::Backend(String::from("ticket counter overflow")))
        {
            Ok(next_id) => next_id,
            Err(error) => return Err((error, batch)),
        };
        let completion = match self.backend.submit_gemv(
            &batch.weights,
            &batch.input,
            &batch.output,
            &batch.params,
            &batch.dispatch,
        ) {
            Ok(completion) => completion,
            Err(error) => return Err((error, batch)),
        };
        state.next_id = next_id;
        state.pending.push(Pending {
            id,
            completion,
            weights: Some(batch.weights),
            input: Some(batch.input),
            output: Some(batch.output),
            params: Some(batch.params),
            live: true,
        });
        Ok(GemvTicket {
            queue: self,
            id,
            consumed: false,
        })
    }

    /// Number of retained pending or completed-but-uncollected batches.
    pub fn pending_count(&self) -> Result<usize, MetalError> {
        Ok(self.lock()?.pending.len())
    }

    /// Mark a dropped ticket as cancelled so its leases stay retained until
    /// the backend reports completion.
    fn cancel(&self, id: u64) {
        if let Ok(mut state) = self.lock() {
            if let Some(pending) = state.pending.iter_mut().find(|pending| pending.id == id) {
                pending.live = false;
            }
        }
    }

    /// Release cancelled pending batches whose backend completion is ready.
    pub fn collect_completed(&self) -> Result<(), MetalError> {
        let mut state = self.lock()?;
        let backend = &self.backend;
        let mut kept = Vec::with_capacity(state.pending.len());
        for pending in state.pending.drain(..) {
            if !pending.live && backend.try_complete(&pending.completion) {
                drop(pending);
            } else {
                kept.push(pending);
            }
        }
        state.pending = kept;
        Ok(())
    }

    fn wait_and_remove(
        &self,
        id: u64,
        take_input: bool,
        take_output: bool,
    ) -> Result<ReturnedLeases<B>, MetalError> {
        let mut state = self.lock()?;
        let position = state
            .pending
            .iter()
            .position(|pending| pending.id == id)
            .ok_or(MetalError::UnknownTicket)?;
        let result = self.backend.wait(&state.pending[position].completion);
        if let Err(error) = result {
            let terminal = error == MetalError::CompletionFailed
                || self
                    .backend
                    .try_complete(&state.pending[position].completion);
            if !terminal {
                state.pending[position].live = false;
                let backend = &self.backend;
                let mut kept = Vec::with_capacity(state.pending.len());
                for other in state.pending.drain(..) {
                    if !other.live && backend.try_complete(&other.completion) {
                        drop(other);
                    } else {
                        kept.push(other);
                    }
                }
                state.pending = kept;
                return Err(error);
            }
            let pending = state.pending.remove(position);
            drop(pending);
            return Err(error);
        }
        let pending = state.pending.remove(position);
        let Pending {
            completion: _,
            weights,
            input,
            output,
            params,
            id: _,
            live: _,
        } = pending;
        drop(weights);
        drop(params);
        let backend = &self.backend;
        let mut kept = Vec::with_capacity(state.pending.len());
        for other in state.pending.drain(..) {
            if !other.live && backend.try_complete(&other.completion) {
                drop(other);
            } else {
                kept.push(other);
            }
        }
        state.pending = kept;
        let input = match input {
            Some(buffer) if take_input => Some(buffer),
            Some(buffer) => {
                drop(buffer);
                None
            }
            None => None,
        };
        let output = match output {
            Some(buffer) if take_output => Some(buffer),
            Some(buffer) => {
                drop(buffer);
                None
            }
            None => None,
        };
        Ok(ReturnedLeases { input, output })
    }

    fn wait_and_remove_gemv(&self, id: u64) -> Result<GemvLeases<B>, MetalError> {
        let mut state = self.lock()?;
        let position = state
            .pending
            .iter()
            .position(|pending| pending.id == id)
            .ok_or(MetalError::UnknownTicket)?;
        let result = self.backend.wait(&state.pending[position].completion);
        if let Err(error) = result {
            let terminal = error == MetalError::CompletionFailed
                || self
                    .backend
                    .try_complete(&state.pending[position].completion);
            if !terminal {
                state.pending[position].live = false;
                let backend = &self.backend;
                let mut kept = Vec::with_capacity(state.pending.len());
                for other in state.pending.drain(..) {
                    if !other.live && backend.try_complete(&other.completion) {
                        drop(other);
                    } else {
                        kept.push(other);
                    }
                }
                state.pending = kept;
                return Err(error);
            }
            let pending = state.pending.remove(position);
            drop(pending);
            return Err(error);
        }
        let pending = state.pending.remove(position);
        let Pending {
            completion: _,
            weights,
            input,
            output,
            params,
            id: _,
            live: _,
        } = pending;
        let backend = &self.backend;
        let mut kept = Vec::with_capacity(state.pending.len());
        for other in state.pending.drain(..) {
            if !other.live && backend.try_complete(&other.completion) {
                drop(other);
            } else {
                kept.push(other);
            }
        }
        state.pending = kept;
        match (weights, input, output, params) {
            (Some(weights), Some(input), Some(output), Some(params)) => Ok(GemvLeases {
                weights,
                input,
                output,
                params,
            }),
            _ => Err(MetalError::UnknownTicket),
        }
    }
}

/// Completion handle for one submitted batch.
pub struct Ticket<'a, B: Backend> {
    queue: &'a Queue<B>,
    id: u64,
    consumed: bool,
}

impl<B: Backend> Ticket<'_, B> {
    /// Wait for completion and release both buffer leases.
    pub fn wait(mut self) -> Result<(), MetalError> {
        self.consumed = true;
        self.queue
            .wait_and_remove(self.id, false, false)
            .map(|_| ())
    }

    /// Wait for completion and return the output buffer lease.
    pub fn wait_output(mut self) -> Result<B::Buffer, MetalError> {
        self.consumed = true;
        self.queue
            .wait_and_remove(self.id, false, true)?
            .output
            .ok_or(MetalError::UnknownTicket)
    }

    /// Wait for completion and return both buffer leases for reuse.
    pub fn wait_buffers(mut self) -> Result<(B::Buffer, B::Buffer), MetalError> {
        self.consumed = true;
        let leases = self.queue.wait_and_remove(self.id, true, true)?;
        match (leases.input, leases.output) {
            (Some(input), Some(output)) => Ok((input, output)),
            _ => Err(MetalError::UnknownTicket),
        }
    }
}

impl<B: Backend> Drop for Ticket<'_, B> {
    fn drop(&mut self) {
        if !self.consumed {
            self.queue.cancel(self.id);
        }
    }
}

/// Completion handle for one GEMV batch and its four buffer leases.
pub struct GemvTicket<'a, B: Backend> {
    queue: &'a Queue<B>,
    id: u64,
    consumed: bool,
}

impl<B: Backend> GemvTicket<'_, B> {
    /// Wait for completion and return all leases for inspection or reuse.
    pub fn wait(mut self) -> Result<GemvLeases<B>, MetalError> {
        self.consumed = true;
        self.queue.wait_and_remove_gemv(self.id)
    }
}

impl<B: Backend> Drop for GemvTicket<'_, B> {
    fn drop(&mut self) {
        if !self.consumed {
            self.queue.cancel(self.id);
        }
    }
}
