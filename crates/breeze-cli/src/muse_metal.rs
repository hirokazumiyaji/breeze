//! Muse Glimmer weights prepared for Breeze's Metal GEMV contract.

use breeze_core::linear::{LinearError, Matrix, MatrixSource};
use breeze_core::quant::{Encoding, pack_row, unpack_row};
use breeze_models::muse_glimmer::config::MuseGlimmerConfig;
use breeze_models::muse_glimmer::weights::{MuseLayerWeights, MuseMatrix, MuseWeights};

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
        let threads = if rows
            .checked_mul(columns)
            .is_some_and(|elements| elements >= 1_000_000)
        {
            std::thread::available_parallelism()
                .map(|parallelism| parallelism.get())
                .unwrap_or(1)
                .min(rows)
        } else {
            1
        };
        if threads <= 1 {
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
        } else {
            let rows_per_chunk = rows.div_ceil(threads);
            let chunk_bytes = rows_per_chunk
                .checked_mul(row_stride)
                .ok_or_else(|| BackendError::Io(String::from("affine chunk overflow")))?;
            let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (chunk_index, chunk) in bytes.chunks_mut(chunk_bytes).enumerate() {
                    let first_row = chunk_index * rows_per_chunk;
                    let rows_in_chunk = rows_in_chunk(rows, first_row, rows_per_chunk);
                    let handle = scope.spawn(move || -> Result<(), String> {
                        for local_row in 0..rows_in_chunk {
                            let row = first_row + local_row;
                            let values = matrix
                                .row(row, columns)
                                .map_err(|error| error.to_string())?;
                            let start = local_row * row_stride;
                            pack_row(
                                &values,
                                Encoding::affine4(),
                                &mut chunk[start..start + row_stride],
                            )
                            .map_err(|error| format!("affine row packing failed: {error}"))?;
                        }
                        Ok(())
                    });
                    handles.push(handle);
                }
                handles
                    .into_iter()
                    .map(|handle| {
                        handle.join().unwrap_or_else(|_| {
                            Err(String::from("affine conversion thread panicked"))
                        })
                    })
                    .collect()
            });
            for result in results {
                result.map_err(BackendError::Io)?;
            }
        }
        Ok(Self {
            rows,
            columns,
            bytes,
        })
    }

    pub fn from_parts(rows: usize, columns: usize, bytes: Vec<u8>) -> Result<Self, BackendError> {
        let encoding = Encoding::affine4();
        let row_stride = encoding
            .row_bytes(columns)
            .map_err(|error| BackendError::Io(format!("affine row packing failed: {error}")))?;
        let expected = rows
            .checked_mul(row_stride)
            .ok_or_else(|| BackendError::Io(String::from("affine matrix size overflow")))?;
        if bytes.len() != expected {
            return Err(BackendError::Io(String::from(
                "affine matrix cache has the wrong size",
            )));
        }
        Ok(Self {
            rows,
            columns,
            bytes,
        })
    }

    pub fn concat_rows(parts: &[&Self]) -> Result<Self, BackendError> {
        let Some(first) = parts.first() else {
            return Err(BackendError::Io(String::from(
                "cannot concatenate an empty matrix list",
            )));
        };
        let columns = first.columns;
        let encoding = Encoding::affine4();
        let row_stride = encoding
            .row_bytes(columns)
            .map_err(|error| BackendError::Io(format!("affine row packing failed: {error}")))?;
        let mut rows = 0_usize;
        for part in parts {
            if part.columns != columns {
                return Err(BackendError::Io(String::from(
                    "cannot concatenate matrices with different columns",
                )));
            }
            rows = rows
                .checked_add(part.rows)
                .ok_or_else(|| BackendError::Io(String::from("affine concatenation overflow")))?;
        }
        let total = rows
            .checked_mul(row_stride)
            .ok_or_else(|| BackendError::Io(String::from("affine matrix size overflow")))?;
        let mut bytes = Vec::with_capacity(total);
        for part in parts {
            bytes.extend_from_slice(&part.bytes);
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

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn row_values(&self, row: usize) -> Result<Vec<f32>, BackendError> {
        if row >= self.rows {
            return Err(BackendError::Io(String::from("affine row out of range")));
        }
        let encoding = Encoding::affine4();
        let row_stride = encoding
            .row_bytes(self.columns)
            .map_err(|error| BackendError::Io(format!("affine row stride failed: {error}")))?;
        let start = row * row_stride;
        let mut values = vec![0.0_f32; self.columns];
        unpack_row(
            &self.bytes[start..start + row_stride],
            self.columns,
            Encoding::affine4(),
            &mut values,
        )
        .map_err(|error| BackendError::Io(format!("affine row unpack failed: {error}")))?;
        Ok(values)
    }

    #[cfg(target_os = "macos")]
    pub fn into_resident(
        self,
        executor: &breeze_metal::GemvExecutor,
    ) -> Result<breeze_metal::ResidentMatrix, BackendError> {
        let matrix = self.matrix().map_err(|error| {
            BackendError::Io(format!("affine matrix descriptor failed: {error}"))
        })?;
        executor
            .load_resident(&matrix, &self.source())
            .map_err(|error| BackendError::Budget(format!("Metal weight upload failed: {error}")))
    }

    #[cfg(target_os = "macos")]
    pub fn linear(
        &self,
        executor: &mut breeze_metal::GemvExecutor,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), breeze_metal::GemvError> {
        use breeze_core::linear::Activations;
        let matrix = self.matrix()?;
        let mut input_host = Vec::with_capacity(input.len());
        input_host.extend_from_slice(input);
        executor.linear(
            &matrix,
            &self.source(),
            &Activations::new(&mut input_host),
            &mut Activations::new(output),
        )?;
        Ok(())
    }
}

fn rows_in_chunk(total: usize, first: usize, rows_per_chunk: usize) -> usize {
    if first >= total {
        0
    } else {
        rows_per_chunk.min(total - first)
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

/// Converted layer weights for a Metal Muse forward.
pub struct AffineMuseLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub q_proj: AffineMatrix,
    pub k_proj: AffineMatrix,
    pub v_proj: AffineMatrix,
    pub o_proj: AffineMatrix,
    pub attention_gate: AffineMatrix,
    pub mlp_gate: AffineMatrix,
    pub mlp_up: AffineMatrix,
    pub mlp_down: AffineMatrix,
}

/// Complete Muse weight set converted to affine4 for Metal GEMV.
pub struct AffineMuseWeights {
    pub embed_tokens: AffineMatrix,
    pub lm_head: AffineMatrix,
    pub final_norm: Vec<f32>,
    pub layers: Vec<AffineMuseLayerWeights>,
}

impl AffineMuseLayerWeights {
    fn from_muse(
        layer: &MuseLayerWeights,
        hidden: usize,
        intermediate: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Result<Self, BackendError> {
        Ok(Self {
            input_layernorm: layer_weights_copy(&layer.input_layernorm),
            post_attention_layernorm: layer_weights_copy(&layer.post_attention_layernorm),
            pre_feedforward_layernorm: layer_weights_copy(&layer.pre_feedforward_layernorm),
            post_feedforward_layernorm: layer_weights_copy(&layer.post_feedforward_layernorm),
            q_proj: AffineMatrix::from_muse(&layer.q_proj, q_dim, hidden)?,
            k_proj: AffineMatrix::from_muse(&layer.k_proj, kv_dim, hidden)?,
            v_proj: AffineMatrix::from_muse(&layer.v_proj, kv_dim, hidden)?,
            o_proj: AffineMatrix::from_muse(&layer.o_proj, hidden, q_dim)?,
            attention_gate: AffineMatrix::from_muse(&layer.attention_gate, q_dim, hidden)?,
            mlp_gate: AffineMatrix::from_muse(&layer.mlp_gate, intermediate, hidden)?,
            mlp_up: AffineMatrix::from_muse(&layer.mlp_up, intermediate, hidden)?,
            mlp_down: AffineMatrix::from_muse(&layer.mlp_down, hidden, intermediate)?,
        })
    }
}

fn layer_weights_copy(values: &[f32]) -> Vec<f32> {
    let mut copy = Vec::with_capacity(values.len());
    copy.extend_from_slice(values);
    copy
}

impl AffineMuseWeights {
    pub fn from_muse(
        config: &MuseGlimmerConfig,
        weights: &MuseWeights,
    ) -> Result<Self, BackendError> {
        weights.validate(config)?;
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let vocab = config.vocab_size();
        let q_dim = config.num_attention_heads() * config.head_dim();
        let kv_dim = config.num_key_value_heads() * config.head_dim();
        let mut layers = Vec::with_capacity(config.num_hidden_layers());
        for layer in &weights.layers {
            layers.push(AffineMuseLayerWeights::from_muse(
                layer,
                hidden,
                intermediate,
                q_dim,
                kv_dim,
            )?);
        }
        Ok(Self {
            embed_tokens: AffineMatrix::from_muse(&weights.embed_tokens, vocab, hidden)?,
            lm_head: AffineMatrix::from_muse(&weights.lm_head, vocab, hidden)?,
            final_norm: layer_weights_copy(&weights.final_norm),
            layers,
        })
    }
}

/// Layer weights uploaded to resident Metal buffers.
#[cfg(target_os = "macos")]
pub struct ResidentMuseLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub qkv_gate: breeze_metal::ResidentMatrix,
    pub o_proj: breeze_metal::ResidentMatrix,
    pub mlp_gate_up: breeze_metal::ResidentMatrix,
    pub mlp_down: breeze_metal::ResidentMatrix,
}

/// Complete Muse weight set uploaded to resident Metal buffers.
#[cfg(target_os = "macos")]
pub struct ResidentMuseWeights {
    pub embed_tokens: AffineMatrix,
    pub lm_head: breeze_metal::ResidentMatrix,
    pub final_norm: Vec<f32>,
    pub layers: Vec<ResidentMuseLayerWeights>,
}

#[cfg(target_os = "macos")]
impl ResidentMuseWeights {
    pub fn from_affine(
        executor: &breeze_metal::GemvExecutor,
        affine: AffineMuseWeights,
    ) -> Result<Self, BackendError> {
        let AffineMuseWeights {
            embed_tokens,
            lm_head,
            final_norm,
            layers,
        } = affine;
        let lm_head = lm_head.into_resident(executor)?;
        let mut resident_layers = Vec::with_capacity(layers.len());
        for layer in layers {
            let AffineMuseLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attention_gate,
                mlp_gate,
                mlp_up,
                mlp_down,
            } = layer;
            let qkv_gate_host =
                AffineMatrix::concat_rows(&[&q_proj, &k_proj, &v_proj, &attention_gate])?;
            let mlp_gate_up_host = AffineMatrix::concat_rows(&[&mlp_gate, &mlp_up])?;
            resident_layers.push(ResidentMuseLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                qkv_gate: qkv_gate_host.into_resident(executor)?,
                o_proj: o_proj.into_resident(executor)?,
                mlp_gate_up: mlp_gate_up_host.into_resident(executor)?,
                mlp_down: mlp_down.into_resident(executor)?,
            });
        }
        Ok(Self {
            embed_tokens,
            lm_head,
            final_norm,
            layers: resident_layers,
        })
    }
}
