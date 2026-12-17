//! Host shard adapter for the portable linear-operation contract.

use breeze_core::linear::{LinearError, Matrix, MatrixSource};
use breeze_core::quant::Encoding;
use breeze_core::tensor::ByteRange;

use crate::shards::Shard;

/// Expose a packed matrix window from an opened safetensors shard through
/// `Shard::read_into` without materializing a decoded matrix.
pub struct ShardMatrixSource<'a> {
    shard: &'a Shard,
    base_offset: u64,
    rows: usize,
    columns: usize,
    row_stride: usize,
    encoding: Encoding,
}

impl<'a> ShardMatrixSource<'a> {
    pub fn new(shard: &'a Shard, base_offset: u64, matrix: &Matrix) -> Self {
        Self {
            shard,
            base_offset,
            rows: matrix.rows(),
            columns: matrix.columns(),
            row_stride: matrix.row_stride(),
            encoding: copy_encoding(matrix.encoding()),
        }
    }
}

impl MatrixSource for ShardMatrixSource<'_> {
    fn read_rows(
        &self,
        matrix: &Matrix,
        first_row: usize,
        destination: &mut [u8],
    ) -> Result<(), LinearError> {
        if matrix.rows() != self.rows
            || matrix.columns() != self.columns
            || matrix.row_stride() != self.row_stride
            || matrix.encoding() != &self.encoding
        {
            return Err(LinearError::InvalidSource);
        }
        if destination.is_empty() || !destination.len().is_multiple_of(self.row_stride) {
            return Err(LinearError::InvalidSource);
        }
        let rows = destination.len() / self.row_stride;
        let end_row = first_row
            .checked_add(rows)
            .ok_or(LinearError::InvalidSource)?;
        if end_row > self.rows {
            return Err(LinearError::InvalidSource);
        }
        let row_offset = first_row
            .checked_mul(self.row_stride)
            .and_then(|value| u64::try_from(value).ok())
            .and_then(|value| self.base_offset.checked_add(value))
            .ok_or(LinearError::InvalidSource)?;
        let range = ByteRange::new(row_offset, destination.len() as u64)
            .map_err(|_| LinearError::InvalidSource)?;
        self.shard
            .read_into(range, destination)
            .map_err(|_| LinearError::InvalidSource)
    }
}

fn copy_encoding(encoding: &Encoding) -> Encoding {
    match encoding {
        Encoding::Bf16 => Encoding::Bf16,
        Encoding::I64 => Encoding::I64,
        Encoding::Affine { bits, group } => Encoding::Affine {
            bits: *bits,
            group: *group,
        },
    }
}
