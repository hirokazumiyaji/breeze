//! Muse Glimmer weights prepared for Breeze's Metal GEMV contract.

use breeze_core::linear::{LinearError, Matrix, MatrixSource};
use breeze_core::quant::{Encoding, pack_row};
use breeze_models::muse_glimmer::weights::MuseMatrix;

use crate::backend::BackendError;

/// One Muse matrix packed as Breeze affine4 rows for `GemvExecutor`.
pub struct AffineMatrix {
    rows: usize,
    columns: usize,
    bytes: Vec<u8>,
}

impl AffineMatrix {
    pub fn from_muse(
        matrix: &MuseMatrix,
        rows: usize,
        columns: usize,
    ) -> Result<Self, BackendError> {
        matrix.rows_columns(rows, columns)?;
        let encoding = Encoding::affine4();
        let row_stride = encoding
            .row_bytes(columns)
            .map_err(|error| BackendError::Io(format!("affine row packing failed: {error}")))?;
        let total = rows
            .checked_mul(row_stride)
            .ok_or_else(|| BackendError::Io(String::from("affine matrix size overflow")))?;
        let mut bytes = vec![0_u8; total];
        for row in 0..rows {
            let values = matrix.row(row, columns)?;
            let start = row * row_stride;
            pack_row(
                &values,
                Encoding::affine4(),
                &mut bytes[start..start + row_stride],
            )
            .map_err(|error| BackendError::Io(format!("affine row packing failed: {error}")))?;
        }
        Ok(Self {
            rows,
            columns,
            bytes,
        })
    }

    pub fn matrix(&self) -> Result<Matrix, LinearError> {
        Matrix::new(self.rows, self.columns, Encoding::affine4())
    }

    pub fn source(&self) -> AffineMatrixSource<'_> {
        AffineMatrixSource {
            rows: self.rows,
            columns: self.columns,
            row_stride: self.matrix().map(|matrix| matrix.row_stride()).unwrap_or(0),
            bytes: &self.bytes,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Row source over a prepared affine4 matrix.
pub struct AffineMatrixSource<'a> {
    rows: usize,
    columns: usize,
    row_stride: usize,
    bytes: &'a [u8],
}

impl MatrixSource for AffineMatrixSource<'_> {
    fn read_rows(
        &self,
        matrix: &Matrix,
        first_row: usize,
        destination: &mut [u8],
    ) -> Result<(), LinearError> {
        if matrix.rows() != self.rows
            || matrix.columns() != self.columns
            || matrix.row_stride() != self.row_stride
            || matrix.encoding() != &Encoding::affine4()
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
        let start = first_row
            .checked_mul(self.row_stride)
            .ok_or(LinearError::InvalidSource)?;
        let end = end_row
            .checked_mul(self.row_stride)
            .ok_or(LinearError::InvalidSource)?;
        let source = self
            .bytes
            .get(start..end)
            .ok_or(LinearError::InvalidSource)?;
        destination.copy_from_slice(source);
        Ok(())
    }
}
