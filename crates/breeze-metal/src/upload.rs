//! Two bounded upload slots shared by tiled GEMV dispatches.

use crate::device::MetalBuffer;
use crate::{Device, MetalError};

const SLOT_WORDS_GUARD_BYTES: usize = 4;
const GUARD_BITS: u32 = 0x7fc0_dead;

struct UploadSlot {
    buffer: Option<MetalBuffer>,
}

/// Bounded reusable upload buffers. A slot is pinned while its buffer lease is
/// owned by a queue ticket and becomes available only after completion.
pub struct UploadSlots {
    slots: Vec<UploadSlot>,
    capacity: usize,
    aligned_capacity: usize,
}

impl UploadSlots {
    pub fn new(device: &Device, slot_bytes: usize) -> Result<Self, MetalError> {
        if slot_bytes == 0 {
            return Err(MetalError::InvalidBuffer(String::from(
                "upload slot must not be empty",
            )));
        }
        let aligned_capacity = align_up(slot_bytes, 4)
            .ok_or_else(|| MetalError::InvalidBuffer(String::from("upload slot size overflow")))?;
        let allocation = aligned_capacity
            .checked_add(SLOT_WORDS_GUARD_BYTES)
            .ok_or_else(|| MetalError::InvalidBuffer(String::from("upload slot size overflow")))?;
        let mut slots = Vec::with_capacity(2);
        for _ in 0..2 {
            let buffer = device.create_buffer(allocation as u64, &[])?;
            device.write_buffer(&buffer, aligned_capacity as u64, &GUARD_BITS.to_le_bytes())?;
            slots.push(UploadSlot {
                buffer: Some(buffer),
            });
        }
        Ok(Self {
            slots,
            capacity: slot_bytes,
            aligned_capacity,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn aligned_capacity(&self) -> usize {
        self.aligned_capacity
    }

    pub fn pinned(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.buffer.is_none())
            .count()
    }

    pub fn available(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.buffer.is_some())
            .count()
    }

    pub fn acquire(&mut self) -> Result<(usize, MetalBuffer), MetalError> {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(buffer) = slot.buffer.take() {
                return Ok((index, buffer));
            }
        }
        Err(MetalError::InvalidBuffer(String::from(
            "no free upload slot",
        )))
    }

    pub fn release(&mut self, index: usize, buffer: MetalBuffer) -> Result<(), MetalError> {
        let Some(slot) = self.slots.get_mut(index) else {
            return Err(MetalError::InvalidBuffer(String::from(
                "upload slot index is invalid",
            )));
        };
        if slot.buffer.is_some() {
            return Err(MetalError::InvalidBuffer(String::from(
                "upload slot is already available",
            )));
        }
        slot.buffer = Some(buffer);
        Ok(())
    }

    /// Upload packed rows into one slot, zero-padding to a word boundary.
    pub fn upload(
        &self,
        device: &Device,
        buffer: &MetalBuffer,
        data: &[u8],
    ) -> Result<(), MetalError> {
        if data.len() > self.capacity {
            return Err(MetalError::InvalidBuffer(String::from(
                "tile exceeds upload slot capacity",
            )));
        }
        let aligned = align_up(data.len(), 4)
            .ok_or_else(|| MetalError::InvalidBuffer(String::from("tile size overflow")))?;
        if aligned > self.aligned_capacity {
            return Err(MetalError::InvalidBuffer(String::from(
                "tile exceeds aligned upload slot capacity",
            )));
        }
        let prefix = data.len() & !3;
        if prefix > 0 {
            device.write_buffer(buffer, 0, &data[..prefix])?;
        }
        if prefix < data.len() {
            let mut tail = [0_u8; 4];
            tail[..data.len() - prefix].copy_from_slice(&data[prefix..]);
            device.write_buffer(buffer, prefix as u64, &tail)?;
        }
        Ok(())
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - remainder)
    }
}
