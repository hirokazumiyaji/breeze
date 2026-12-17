//! Portable linear-operation descriptors and execution contracts.

use crate::quant::Encoding;

/// Linear operation failures before any host or device work.
#[derive(Debug, PartialEq, Eq)]
pub enum LinearError {
    InvalidDimensions,
    UnsupportedEncoding,
    RowTooLarge { row_bytes: usize, slot_bytes: usize },
    InvalidActivations { expected: usize, actual: usize },
    InvalidSource,
    InvalidTilePlan,
    NonFiniteInput,
    NonFiniteWeights,
}

impl core::fmt::Display for LinearError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("linear dimensions are invalid"),
            Self::UnsupportedEncoding => formatter.write_str("linear encoding is not supported"),
            Self::RowTooLarge {
                row_bytes,
                slot_bytes,
            } => write!(
                formatter,
                "matrix row needs {row_bytes} bytes but an upload slot holds {slot_bytes}"
            ),
            Self::InvalidActivations { expected, actual } => write!(
                formatter,
                "activation length {actual} does not match expected {expected}"
            ),
            Self::InvalidSource => formatter.write_str("matrix source does not match the plan"),
            Self::InvalidTilePlan => formatter.write_str("matrix tile plan is invalid"),
            Self::NonFiniteInput => formatter.write_str("linear input is not finite"),
            Self::NonFiniteWeights => {
                formatter.write_str("linear weights or metadata are not finite")
            }
        }
    }
}

impl core::error::Error for LinearError {}

/// A row-major packed matrix descriptor for one GEMV.
#[derive(Debug, PartialEq, Eq)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    encoding: Encoding,
    row_stride: usize,
}

impl Matrix {
    /// Validate a BF16 or 2/3/4/6-bit affine matrix shape and packed row stride.
    pub fn new(rows: usize, columns: usize, encoding: Encoding) -> Result<Self, LinearError> {
        if rows == 0 || columns == 0 {
            return Err(LinearError::InvalidDimensions);
        }
        let supported = matches!(
            &encoding,
            Encoding::Bf16
                | Encoding::Affine { bits: 2, group: 32 }
                | Encoding::Affine { bits: 2, group: 64 }
                | Encoding::Affine { bits: 3, group: 32 }
                | Encoding::Affine { bits: 3, group: 64 }
                | Encoding::Affine { bits: 4, group: 32 }
                | Encoding::Affine { bits: 4, group: 64 }
                | Encoding::Affine { bits: 6, group: 32 }
                | Encoding::Affine { bits: 6, group: 64 }
        );
        if !supported {
            return Err(LinearError::UnsupportedEncoding);
        }
        let row_stride = encoding
            .row_bytes(columns)
            .map_err(|_| LinearError::InvalidDimensions)?;
        Ok(Self {
            rows,
            columns,
            encoding,
            row_stride,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn encoding(&self) -> &Encoding {
        &self.encoding
    }

    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Split rows into bounded tiles for one upload slot.
    pub fn tile_plan(&self, slot_bytes: usize) -> Result<TilePlan, LinearError> {
        self.tile_plan_with_max_rows(slot_bytes, usize::MAX)
    }

    /// Split rows into bounded tiles for one upload slot and a dispatch row
    /// limit.
    pub fn tile_plan_with_max_rows(
        &self,
        slot_bytes: usize,
        max_rows: usize,
    ) -> Result<TilePlan, LinearError> {
        if max_rows == 0 {
            return Err(LinearError::InvalidTilePlan);
        }
        if slot_bytes == 0 || self.row_stride > slot_bytes {
            return Err(LinearError::RowTooLarge {
                row_bytes: self.row_stride,
                slot_bytes,
            });
        }
        let rows_per_tile = (slot_bytes / self.row_stride).min(self.rows).min(max_rows);
        if rows_per_tile == 0 {
            return Err(LinearError::InvalidTilePlan);
        }
        let tiles = self
            .rows
            .checked_add(rows_per_tile - 1)
            .ok_or(LinearError::InvalidTilePlan)?
            / rows_per_tile;
        let tile_bytes = rows_per_tile
            .checked_mul(self.row_stride)
            .ok_or(LinearError::InvalidTilePlan)?;
        let total_transfer_bytes = self
            .rows
            .checked_mul(self.row_stride)
            .ok_or(LinearError::InvalidTilePlan)?;
        Ok(TilePlan {
            rows_per_tile,
            tiles,
            tile_bytes,
            total_transfer_bytes,
        })
    }
}

/// Deterministic row tiling for a matrix and upload-slot capacity.
#[derive(Debug, PartialEq, Eq)]
pub struct TilePlan {
    rows_per_tile: usize,
    tiles: usize,
    tile_bytes: usize,
    total_transfer_bytes: usize,
}

impl TilePlan {
    pub fn rows_per_tile(&self) -> usize {
        self.rows_per_tile
    }

    pub fn tiles(&self) -> usize {
        self.tiles
    }

    pub fn tile_bytes(&self) -> usize {
        self.tile_bytes
    }

    pub fn total_transfer_bytes(&self) -> usize {
        self.total_transfer_bytes
    }
}

/// Borrowed host activations for one linear operation.
pub struct Activations<'a> {
    values: &'a mut [f32],
}

impl<'a> Activations<'a> {
    pub fn new(values: &'a mut [f32]) -> Self {
        Self { values }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn as_slice(&self) -> &[f32] {
        self.values
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.values
    }
}

/// Host row source for packed matrix windows.
///
/// The CLI adapts `Shard::read_into` to this trait; tests use bounded
/// in-memory rows. Implementations must copy exactly the whole packed rows
/// requested and never retain the destination.
pub trait MatrixSource {
    fn read_rows(
        &self,
        matrix: &Matrix,
        first_row: usize,
        destination: &mut [u8],
    ) -> Result<(), LinearError>;
}

/// Execution contract implemented by a device adapter.
pub trait LinearOps {
    type Ticket;
    type Error;

    fn linear(
        &mut self,
        matrix: &Matrix,
        source: &dyn MatrixSource,
        input: &Activations<'_>,
        output: &mut Activations<'_>,
    ) -> Result<Self::Ticket, Self::Error>;
}
