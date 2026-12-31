#![forbid(unsafe_code)]

//! Host-side library for the Breeze command line tool.

#[cfg(feature = "serve")]
pub mod api;
pub mod backend;
pub mod bench;
pub mod convert;
pub mod disk_cache;
pub mod generate;
#[cfg(feature = "structured")]
pub mod grammar;
pub mod hardware;
pub mod json;
pub mod linear;
#[cfg(feature = "serve")]
pub mod messages;
pub mod muse_backend;
#[cfg(target_os = "macos")]
pub mod muse_cache;
pub mod muse_draft;
pub mod muse_gguf;
#[cfg(target_os = "macos")]
pub mod muse_gpu;
pub mod muse_int4;
pub mod muse_metal;
#[cfg(target_os = "macos")]
pub mod muse_metal_forward;
pub mod muse_tokenizer;
pub mod muse_tools;
pub mod options;
pub mod pictures;
mod requests;
#[cfg(feature = "serve")]
pub mod responses;
pub mod run;
pub mod sampling;
#[cfg(feature = "serve")]
pub mod serve;
pub mod shards;
mod sliding;
pub mod speculate;
#[cfg(feature = "serve")]
pub mod sse;
pub mod tokenizer;
#[cfg(feature = "structured")]
pub mod tools;
pub mod windows;
pub mod worker;
