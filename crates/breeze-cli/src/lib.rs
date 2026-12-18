#![forbid(unsafe_code)]

//! Host-side library for the Breeze command line tool.

pub mod backend;
pub mod bench;
pub mod convert;
pub mod generate;
#[cfg(feature = "structured")]
pub mod grammar;
pub mod hardware;
pub mod json;
pub mod linear;
pub mod options;
pub mod run;
pub mod shards;
pub mod speculate;
pub mod tokenizer;
#[cfg(feature = "structured")]
pub mod tools;
pub mod windows;
pub mod worker;
