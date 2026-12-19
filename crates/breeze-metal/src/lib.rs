#![forbid(unsafe_code)]

//! Safe Metal host adapter for Breeze.

use breeze_core as _;

#[cfg(target_os = "macos")]
pub mod arena;
pub mod device;
#[cfg(target_os = "macos")]
pub(crate) mod gdn;
#[cfg(target_os = "macos")]
pub mod gemv;
pub mod pipeline;
#[cfg(target_os = "macos")]
pub(crate) mod ple;
#[cfg(target_os = "macos")]
pub(crate) mod qsa;
pub mod queue;
#[cfg(target_os = "macos")]
pub(crate) mod routing;
#[cfg(target_os = "macos")]
pub mod upload;

#[cfg(target_os = "macos")]
pub use arena::{Arena, ArenaError, ArenaSlice};
pub use device::Device;
#[cfg(target_os = "macos")]
pub use gemv::{GemvError, GemvExecutor, ResidentMatrix};
pub use pipeline::{DeviceCaps, PipelineError, PipelineId, Policy, Shape, select_pipeline};
pub use queue::{
    Backend, Batch, GemvBatch, GemvDispatch, GemvEncoding, GemvLeases, GemvTicket, Queue, Ticket,
};

/// Failures from the safe Metal adapter and queue.
#[derive(Debug, PartialEq, Eq)]
pub enum MetalError {
    UnsupportedPlatform,
    NoAdapter(String),
    DeviceRequest(String),
    Shader(String),
    InvalidBuffer(String),
    InvalidDispatch,
    MissingPipeline,
    UnknownPipeline,
    UnknownTicket,
    Backend(String),
    CompletionFailed,
    Readback(String),
}

impl core::fmt::Display for MetalError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnsupportedPlatform => formatter.write_str("Metal adapter requires macOS"),
            Self::NoAdapter(detail) => write!(formatter, "no Metal adapter: {detail}"),
            Self::DeviceRequest(detail) => {
                write!(formatter, "Metal device request failed: {detail}")
            }
            Self::Shader(detail) => write!(formatter, "Metal shader validation failed: {detail}"),
            Self::InvalidBuffer(detail) => write!(formatter, "invalid buffer: {detail}"),
            Self::InvalidDispatch => formatter.write_str("invalid dispatch count"),
            Self::MissingPipeline => formatter.write_str("missing pipeline name"),
            Self::UnknownPipeline => formatter.write_str("unknown pipeline name"),
            Self::UnknownTicket => formatter.write_str("unknown completion ticket"),
            Self::Backend(detail) => write!(formatter, "Metal queue failed: {detail}"),
            Self::CompletionFailed => formatter.write_str("Metal completion failed"),
            Self::Readback(detail) => write!(formatter, "Metal readback failed: {detail}"),
        }
    }
}

impl std::error::Error for MetalError {}
