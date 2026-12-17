#![no_std]
#![forbid(unsafe_code)]

//! Pure, allocator-free domain logic for Breeze.

pub mod budget;
pub mod index;
pub mod lifetime;
pub mod linear;
pub mod pages;
pub mod pressure;
pub mod quant;
pub mod session;
pub mod tensor;
