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

struct Pending<B: Backend> {
    id: u64,
    completion: B::Completion,
    input: B::Buffer,
    output: B::Buffer,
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
            input: batch.input,
            output: batch.output,
            live: true,
        });
        Ok(Ticket {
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
            input,
            output,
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
        let input = if take_input {
            Some(input)
        } else {
            drop(input);
            None
        };
        let output = if take_output {
            Some(output)
        } else {
            drop(output);
            None
        };
        Ok(ReturnedLeases { input, output })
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
