//! Safe Metal GEMV execution over BF16 and 2/3/4/6-bit affine weights.

use std::fmt;
use std::num::NonZeroU64;
use std::sync::mpsc;

use crate::device::{MetalBackend, MetalBuffer, MetalCompletion};
use crate::queue::{GemvBatch, GemvDispatch, GemvEncoding, GemvLeases, GemvTicket};
use crate::upload::UploadSlots;
use crate::{Device, MetalError};
use breeze_core::budget::MemoryPlan;
use breeze_core::linear::{Activations, LinearError, LinearOps, Matrix, MatrixSource};
use breeze_core::quant::Encoding;

const OUTPUT_GUARD_WORDS: usize = 2;
const OUTPUT_GUARD_BITS: u32 = 0x7fc0_dead;
const RESIDENT_CHUNK_BYTES: usize = 256 * 1024 * 1024;

/// Failures from the linear operator.
#[derive(Debug, PartialEq, Eq)]
pub enum GemvError {
    Linear(LinearError),
    Metal(MetalError),
}

impl fmt::Display for GemvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Linear(error) => write!(formatter, "linear plan failed: {error}"),
            Self::Metal(error) => write!(formatter, "GEMV device failed: {error}"),
        }
    }
}

impl std::error::Error for GemvError {}

impl From<LinearError> for GemvError {
    fn from(error: LinearError) -> Self {
        Self::Linear(error)
    }
}

impl From<MetalError> for GemvError {
    fn from(error: MetalError) -> Self {
        Self::Metal(error)
    }
}

pub(crate) struct GemvSubmission<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub weights: &'a MetalBuffer,
    pub input: &'a MetalBuffer,
    pub output: &'a MetalBuffer,
    pub params: &'a MetalBuffer,
    pub dispatch: &'a GemvDispatch,
    pub max_workgroups: u32,
}

pub(crate) struct GemvPipelines {
    layout: wgpu::BindGroupLayout,
    bf16: wgpu::ComputePipeline,
    affine: wgpu::ComputePipeline,
    affine4_group64: wgpu::ComputePipeline,
}

impl GemvPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, MetalError> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-dequant-gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/dequant_gemv.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("breeze-dequant-gemv"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("breeze-dequant-gemv"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let bf16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-dequant-gemv-bf16"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gemv_bf16"),
            compilation_options: Default::default(),
            cache: None,
        });
        let affine = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-dequant-gemv-affine"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gemv_affine"),
            compilation_options: Default::default(),
            cache: None,
        });
        let affine4_group64 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-dequant-gemv-affine4-group64"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gemv_affine4_group64"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _norm = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-dequant-gemv-norm"),
            layout: None,
            module: &shader,
            entry_point: Some("gemv_bf16_norm"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = crate::device::block_on(device.pop_error_scope()) {
            return Err(MetalError::Shader(format!("{error}")));
        }
        Ok(Self {
            layout,
            bf16,
            affine,
            affine4_group64,
        })
    }

    pub(crate) fn submit(
        &self,
        submission: &GemvSubmission<'_>,
    ) -> Result<MetalCompletion, MetalError> {
        let GemvSubmission {
            device,
            queue,
            weights,
            input,
            output,
            params,
            dispatch,
            max_workgroups,
        } = submission;
        if !crate::queue::valid_gemv_dispatch(dispatch) || dispatch.rows > *max_workgroups {
            return Err(MetalError::InvalidDispatch);
        }
        let required_weight_bytes = u64::from(dispatch.rows)
            .checked_mul(u64::from(dispatch.row_stride))
            .ok_or(MetalError::InvalidDispatch)?;
        let aligned_weight_bytes = (required_weight_bytes + 3) & !3;
        if required_weight_bytes > weights.size()
            || aligned_weight_bytes > weights.size()
            || u64::from(dispatch.columns) * 4 > input.size()
            || u64::from(dispatch.rows) * 4 > output.size()
            || params.size() < 20
        {
            return Err(MetalError::InvalidDispatch);
        }
        if 20 > u64::from(device.limits().max_uniform_buffer_binding_size) {
            return Err(MetalError::InvalidDispatch);
        }
        let (pipeline, rows_per_workgroup) = match dispatch.encoding {
            GemvEncoding::Bf16 => (&self.bf16, 1u32),
            GemvEncoding::Affine4 if dispatch.group == 64 && dispatch.columns % 64 == 0 => {
                (&self.affine4_group64, 32u32)
            }
            GemvEncoding::Affine2
            | GemvEncoding::Affine3
            | GemvEncoding::Affine4
            | GemvEncoding::Affine6 => (&self.affine, 1u32),
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("breeze-dequant-gemv"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: weights.raw(),
                        offset: 0,
                        size: NonZeroU64::new(aligned_weight_bytes),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.raw().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.raw().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: params.raw(),
                        offset: 0,
                        size: NonZeroU64::new(20),
                    }),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("breeze-dequant-gemv"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("breeze-dequant-gemv"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch.rows.div_ceil(rows_per_workgroup), 1, 1);
        }
        let _submission = queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        queue.on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(MetalCompletion::from_receiver(receiver))
    }
}

/// Completion receipt for a completed linear operation.
#[derive(Debug, PartialEq, Eq)]
pub struct Ticket {
    tiles: usize,
    transfer_bytes: usize,
    slot_waits: usize,
    max_in_flight: usize,
}

impl Ticket {
    /// The first implementation waits for completion before returning, so the
    /// ticket is already retired when constructed.
    pub fn wait(self) -> Result<(), GemvError> {
        Ok(())
    }

    pub fn tiles(&self) -> usize {
        self.tiles
    }

    pub fn transfer_bytes(&self) -> usize {
        self.transfer_bytes
    }

    pub fn slot_waits(&self) -> usize {
        self.slot_waits
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }
}

/// A matrix whose packed rows stay resident in a Metal buffer.
pub struct ResidentMatrix {
    rows: usize,
    columns: usize,
    row_stride: usize,
    encoding: GemvEncoding,
    group: u32,
    chunks: Vec<ResidentChunk>,
}

struct ResidentChunk {
    first_row: usize,
    rows: usize,
    buffer: Option<MetalBuffer>,
    input: Option<MetalBuffer>,
    output: Option<MetalBuffer>,
    params: Option<MetalBuffer>,
}

impl ResidentMatrix {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn row_stride(&self) -> usize {
        self.row_stride
    }
}

/// Device-backed linear executor with two bounded upload slots.
pub struct GemvExecutor {
    device: Device,
    slots: UploadSlots,
    slot_bytes: usize,
}

impl GemvExecutor {
    /// Open the Metal device and allocate the two upload slots.
    pub fn open(slot_bytes: usize) -> Result<Self, GemvError> {
        let device = Device::open()?;
        let slots = UploadSlots::new(&device, slot_bytes)?;
        Ok(Self {
            device,
            slots,
            slot_bytes,
        })
    }

    /// Open with two equal slots bounded by the admission plan's transfer
    /// component.
    pub fn open_with_plan(plan: &MemoryPlan) -> Result<Self, GemvError> {
        let half = plan.components.transfer_slots.as_u64() / 2;
        if half <= 4 {
            return Err(LinearError::InvalidTilePlan.into());
        }
        let per_slot = usize::try_from(half).map_err(|_| LinearError::InvalidTilePlan)?;
        let slot_bytes = (per_slot - 4) & !3;
        if slot_bytes == 0 {
            return Err(LinearError::InvalidTilePlan.into());
        }
        Self::open(slot_bytes)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn available_slots(&self) -> usize {
        self.slots.available()
    }

    pub fn pinned_slots(&self) -> usize {
        self.slots.pinned()
    }

    pub fn linear(
        &mut self,
        matrix: &Matrix,
        source: &dyn MatrixSource,
        input: &Activations<'_>,
        output: &mut Activations<'_>,
    ) -> Result<Ticket, GemvError> {
        let rows = matrix.rows();
        let columns = matrix.columns();
        let row_stride = matrix.row_stride();
        let max_workgroups = self.device.max_workgroups();
        if max_workgroups == 0 {
            return Err(LinearError::InvalidTilePlan.into());
        }
        let plan = matrix.tile_plan_with_max_rows(self.slot_bytes, max_workgroups as usize)?;
        let input_values = input.as_slice();
        if input_values.len() != columns {
            return Err(LinearError::InvalidActivations {
                expected: columns,
                actual: input_values.len(),
            }
            .into());
        }
        if output.len() != rows {
            return Err(LinearError::InvalidActivations {
                expected: rows,
                actual: output.len(),
            }
            .into());
        }
        if input_values.iter().any(|value| !value.is_finite()) {
            return Err(LinearError::NonFiniteInput.into());
        }
        let input_bytes = serialize_activations(input_values, columns)?;
        let setup = TileSetup {
            matrix,
            source,
            input_bytes: &input_bytes,
        };
        let output_values = output.as_mut_slice();
        let rows_per_tile = plan.rows_per_tile();
        let mut host_tile = vec![0_u8; plan.tile_bytes()];
        let mut first_row = 0_usize;
        let mut tiles = 0_usize;
        let mut transfer_bytes = 0_usize;
        let mut slot_waits = 0_usize;
        let mut max_in_flight = 0_usize;
        let device = &self.device;
        let slots = &mut self.slots;
        while first_row < rows {
            let mut pending: Vec<PendingTile<'_>> = Vec::with_capacity(2);
            let rows0 = rows_per_tile.min(rows - first_row);
            let tile0 = submit_tile(device, slots, &setup, &mut host_tile, first_row, rows0)?;
            pending.push(tile0);
            let mut next_row = first_row + rows0;
            if next_row < rows {
                let rows1 = rows_per_tile.min(rows - next_row);
                match submit_tile(device, slots, &setup, &mut host_tile, next_row, rows1) {
                    Ok(tile) => pending.push(tile),
                    Err(error) => {
                        let _ = drain_pending(device, slots, pending);
                        return Err(error);
                    }
                }
                next_row += rows1;
            }
            max_in_flight = max_in_flight.max(pending.len());
            let mut remaining = pending.into_iter();
            while let Some(tile) = remaining.next() {
                match process_tile(device, slots, output_values, tile) {
                    Ok(tile_rows) => {
                        transfer_bytes = transfer_bytes
                            .checked_add(
                                tile_rows
                                    .checked_mul(row_stride)
                                    .ok_or(LinearError::InvalidTilePlan)?,
                            )
                            .ok_or(LinearError::InvalidTilePlan)?;
                        tiles += 1;
                        slot_waits += 1;
                    }
                    Err(error) => {
                        let _ = drain_pending(device, slots, remaining);
                        return Err(error);
                    }
                }
            }
            first_row = next_row;
        }
        Ok(Ticket {
            tiles,
            transfer_bytes,
            slot_waits,
            max_in_flight,
        })
    }
    /// Upload all rows of a matrix into resident Metal buffers.
    pub fn load_resident(
        &self,
        matrix: &Matrix,
        source: &dyn MatrixSource,
    ) -> Result<ResidentMatrix, GemvError> {
        let rows = matrix.rows();
        let columns = matrix.columns();
        let row_stride = matrix.row_stride();
        let (encoding, group) = match matrix.encoding() {
            Encoding::Bf16 => (GemvEncoding::Bf16, 0_u32),
            Encoding::Affine { bits, group } => {
                let encoding = match bits {
                    2 => GemvEncoding::Affine2,
                    3 => GemvEncoding::Affine3,
                    4 => GemvEncoding::Affine4,
                    6 => GemvEncoding::Affine6,
                    _ => return Err(LinearError::UnsupportedEncoding.into()),
                };
                (encoding, u32::from(*group))
            }
            _ => return Err(LinearError::UnsupportedEncoding.into()),
        };
        let max_workgroups = usize::try_from(self.device.max_workgroups())
            .map_err(|_| LinearError::InvalidTilePlan)?;
        let binding_budget = usize::try_from(self.device.max_buffer_binding_size())
            .unwrap_or(RESIDENT_CHUNK_BYTES)
            .min(RESIDENT_CHUNK_BYTES);
        let max_rows_by_binding = binding_budget
            .checked_div(row_stride)
            .filter(|rows| *rows > 0)
            .ok_or(LinearError::RowTooLarge {
                row_bytes: row_stride,
                slot_bytes: binding_budget,
            })?;
        let max_rows = max_workgroups.min(max_rows_by_binding);
        if max_rows == 0 {
            return Err(LinearError::InvalidTilePlan.into());
        }
        let mut chunks = Vec::new();
        let mut first_row = 0_usize;
        while first_row < rows {
            let chunk_rows = max_rows.min(rows - first_row);
            let bytes = chunk_rows
                .checked_mul(row_stride)
                .ok_or(LinearError::InvalidTilePlan)?;
            let mut host = vec![0_u8; bytes];
            source
                .read_rows(matrix, first_row, &mut host)
                .map_err(GemvError::Linear)?;
            validate_tile(matrix, &host)?;
            let buffer = self
                .device
                .create_buffer(bytes as u64, &host)
                .map_err(GemvError::Metal)?;
            let input = self
                .device
                .create_buffer((columns * 4) as u64, &[])
                .map_err(GemvError::Metal)?;
            let output_size = (chunk_rows + OUTPUT_GUARD_WORDS)
                .checked_mul(4)
                .ok_or(LinearError::InvalidTilePlan)?;
            let output_buffer = self
                .device
                .create_buffer(output_size as u64, &[])
                .map_err(GemvError::Metal)?;
            let mut guard_bytes = [0_u8; OUTPUT_GUARD_WORDS * 4];
            for guard in 0..OUTPUT_GUARD_WORDS {
                guard_bytes[guard * 4..guard * 4 + 4]
                    .copy_from_slice(&OUTPUT_GUARD_BITS.to_le_bytes());
            }
            self.device
                .write_buffer(&output_buffer, (chunk_rows * 4) as u64, &guard_bytes)
                .map_err(GemvError::Metal)?;
            let mut params_bytes = Vec::with_capacity(20);
            let rows_u32 = u32::try_from(chunk_rows).map_err(|_| LinearError::InvalidDimensions)?;
            let columns_u32 = u32::try_from(columns).map_err(|_| LinearError::InvalidDimensions)?;
            let stride_u32 = u32::try_from(row_stride).map_err(|_| LinearError::InvalidTilePlan)?;
            for value in [rows_u32, columns_u32, stride_u32, group, encoding.bits()] {
                params_bytes.extend_from_slice(&value.to_le_bytes());
            }
            let params = self
                .device
                .create_buffer(20, &params_bytes)
                .map_err(GemvError::Metal)?;
            chunks.push(ResidentChunk {
                first_row,
                rows: chunk_rows,
                buffer: Some(buffer),
                input: Some(input),
                output: Some(output_buffer),
                params: Some(params),
            });
            first_row += chunk_rows;
        }
        Ok(ResidentMatrix {
            rows,
            columns,
            row_stride,
            encoding,
            group,
            chunks,
        })
    }

    /// Run one matrix-vector product against resident Metal weights.
    pub fn linear_resident(
        &mut self,
        resident: &mut ResidentMatrix,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<Ticket, GemvError> {
        if input.len() != resident.columns {
            return Err(LinearError::InvalidActivations {
                expected: resident.columns,
                actual: input.len(),
            }
            .into());
        }
        if output.len() != resident.rows {
            return Err(LinearError::InvalidActivations {
                expected: resident.rows,
                actual: output.len(),
            }
            .into());
        }
        let input_bytes = serialize_activations(input, resident.columns)?;
        let mut tiles = 0_usize;
        let mut transfer_bytes = 0_usize;
        for chunk in &mut resident.chunks {
            let Some(weight_buffer) = chunk.buffer.take() else {
                return Err(LinearError::InvalidTilePlan.into());
            };
            let Some(input_buffer) = chunk.input.take() else {
                chunk.buffer = Some(weight_buffer);
                return Err(LinearError::InvalidTilePlan.into());
            };
            let Some(output_buffer) = chunk.output.take() else {
                chunk.buffer = Some(weight_buffer);
                chunk.input = Some(input_buffer);
                return Err(LinearError::InvalidTilePlan.into());
            };
            let Some(params) = chunk.params.take() else {
                chunk.buffer = Some(weight_buffer);
                chunk.input = Some(input_buffer);
                chunk.output = Some(output_buffer);
                return Err(LinearError::InvalidTilePlan.into());
            };
            if let Err(error) = self.device.write_buffer(&input_buffer, 0, &input_bytes) {
                chunk.buffer = Some(weight_buffer);
                chunk.input = Some(input_buffer);
                chunk.output = Some(output_buffer);
                chunk.params = Some(params);
                return Err(GemvError::Metal(error));
            }
            let encoding = match &resident.encoding {
                GemvEncoding::Bf16 => GemvEncoding::Bf16,
                GemvEncoding::Affine2 => GemvEncoding::Affine2,
                GemvEncoding::Affine3 => GemvEncoding::Affine3,
                GemvEncoding::Affine4 => GemvEncoding::Affine4,
                GemvEncoding::Affine6 => GemvEncoding::Affine6,
            };
            let dispatch = GemvDispatch {
                rows: u32::try_from(chunk.rows).map_err(|_| LinearError::InvalidDimensions)?,
                columns: u32::try_from(resident.columns)
                    .map_err(|_| LinearError::InvalidDimensions)?,
                row_stride: u32::try_from(resident.row_stride)
                    .map_err(|_| LinearError::InvalidTilePlan)?,
                group: resident.group,
                encoding,
            };
            let batch = GemvBatch {
                weights: weight_buffer,
                input: input_buffer,
                output: output_buffer,
                params,
                dispatch,
            };
            let ticket = match self.device.queue().submit_gemv_recover(batch) {
                Ok(ticket) => ticket,
                Err((error, batch)) => {
                    chunk.buffer = Some(batch.weights);
                    chunk.input = Some(batch.input);
                    chunk.output = Some(batch.output);
                    chunk.params = Some(batch.params);
                    return Err(GemvError::Metal(error));
                }
            };
            let leases = match ticket.wait() {
                Ok(leases) => leases,
                Err(error) => return Err(GemvError::Metal(error)),
            };
            let chunk_rows = chunk.rows;
            chunk.buffer = Some(leases.weights);
            chunk.input = Some(leases.input);
            chunk.params = Some(leases.params);
            let output_bytes = self
                .device
                .read_buffer(&leases.output)
                .map_err(GemvError::Metal)?;
            chunk.output = Some(leases.output);
            let expected = (chunk_rows + OUTPUT_GUARD_WORDS)
                .checked_mul(4)
                .ok_or(LinearError::InvalidTilePlan)?;
            if output_bytes.len() != expected {
                return Err(GemvError::Metal(crate::MetalError::Backend(String::from(
                    "resident GEMV output readback size mismatch",
                ))));
            }
            for guard in 0..OUTPUT_GUARD_WORDS {
                let offset = (chunk_rows + guard) * 4;
                let bits = u32::from_le_bytes([
                    output_bytes[offset],
                    output_bytes[offset + 1],
                    output_bytes[offset + 2],
                    output_bytes[offset + 3],
                ]);
                if bits != OUTPUT_GUARD_BITS {
                    return Err(GemvError::Metal(crate::MetalError::Backend(String::from(
                        "resident GEMV output guard was overwritten",
                    ))));
                }
            }
            for row in 0..chunk_rows {
                let offset = row * 4;
                output[chunk.first_row + row] = f32::from_le_bytes([
                    output_bytes[offset],
                    output_bytes[offset + 1],
                    output_bytes[offset + 2],
                    output_bytes[offset + 3],
                ]);
            }
            transfer_bytes = transfer_bytes
                .checked_add(chunk_rows * resident.row_stride)
                .ok_or(LinearError::InvalidTilePlan)?;
            tiles += 1;
        }
        Ok(Ticket {
            tiles,
            transfer_bytes,
            slot_waits: 0,
            max_in_flight: 1,
        })
    }
}

impl LinearOps for GemvExecutor {
    type Ticket = Ticket;
    type Error = GemvError;

    fn linear(
        &mut self,
        matrix: &Matrix,
        source: &dyn MatrixSource,
        input: &Activations<'_>,
        output: &mut Activations<'_>,
    ) -> Result<Self::Ticket, Self::Error> {
        GemvExecutor::linear(self, matrix, source, input, output)
    }
}

struct PendingTile<'a> {
    slot_index: usize,
    first_row: usize,
    rows: usize,
    ticket: GemvTicket<'a, MetalBackend>,
}

fn serialize_activations(values: &[f32], columns: usize) -> Result<Vec<u8>, GemvError> {
    let input_size = columns
        .checked_mul(4)
        .ok_or(LinearError::InvalidDimensions)?;
    if values.len() != columns {
        return Err(LinearError::InvalidActivations {
            expected: columns,
            actual: values.len(),
        }
        .into());
    }
    let mut bytes = Vec::with_capacity(input_size);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

fn read_code(input: &[u8], index: usize, bits: usize) -> u16 {
    let bit_offset = index * bits;
    let byte_offset = bit_offset / 8;
    let shift = bit_offset % 8;
    let mut raw = u16::from(input[byte_offset]) as u32;
    if shift + bits > 8 {
        raw |= (u16::from(input[byte_offset + 1]) as u32) << 8;
    }
    ((raw >> shift) & ((1_u32 << bits) - 1)) as u16
}

fn validate_tile(matrix: &Matrix, tile: &[u8]) -> Result<(), GemvError> {
    let columns = matrix.columns();
    let stride = matrix.row_stride();
    if stride == 0 || tile.len() % stride != 0 {
        return Err(LinearError::InvalidSource.into());
    }
    let rows = tile.len() / stride;
    match matrix.encoding() {
        Encoding::Bf16 => {
            let row_min = columns
                .checked_mul(2)
                .ok_or(LinearError::InvalidDimensions)?;
            if row_min > stride {
                return Err(LinearError::InvalidSource.into());
            }
            for row in 0..rows {
                let start = row * stride;
                let row_bytes = &tile[start..start + row_min];
                let mut chunks = row_bytes.chunks_exact(8);
                for chunk in &mut chunks {
                    let word = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let exponent = word & 0x7f80_7f80_7f80_7f80;
                    let carry = exponent.wrapping_add(0x0080_0080_0080_0080);
                    if carry & 0x8000_8000_8000_8000 != 0 {
                        return Err(LinearError::NonFiniteWeights.into());
                    }
                }
                for chunk in chunks.remainder().chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    if bits & 0x7f80 == 0x7f80 {
                        return Err(LinearError::NonFiniteWeights.into());
                    }
                }
            }
        }
        Encoding::Affine { bits, group } => {
            let bits = usize::from(*bits);
            if !matches!(bits, 2 | 3 | 4 | 6) {
                return Err(LinearError::UnsupportedEncoding.into());
            }
            let group = usize::from(*group);
            if group != 32 && group != 64 {
                return Err(LinearError::UnsupportedEncoding.into());
            }
            let groups = columns
                .checked_add(group - 1)
                .ok_or(LinearError::InvalidDimensions)?
                / group;
            let group_bytes = 4 + group * bits / 8;
            let row_min = groups
                .checked_mul(group_bytes)
                .ok_or(LinearError::InvalidDimensions)?;
            if row_min > stride {
                return Err(LinearError::InvalidSource.into());
            }
            for row in 0..rows {
                for group_index in 0..groups {
                    let base = row * stride + group_index * group_bytes;
                    let scale = u16::from_le_bytes([tile[base], tile[base + 1]]);
                    let minimum = u16::from_le_bytes([tile[base + 2], tile[base + 3]]);
                    let scale_nonfinite = (scale >> 10) & 0x1f == 0x1f;
                    let minimum_nonfinite = (minimum >> 10) & 0x1f == 0x1f;
                    if scale & 0x8000 != 0 || scale_nonfinite || minimum_nonfinite {
                        return Err(LinearError::NonFiniteWeights.into());
                    }
                    let valid = (columns - group_index * group).min(group);
                    let codes = &tile[base + 4..base + 4 + group * bits / 8];
                    if scale & 0x7fff == 0 {
                        if codes.iter().any(|byte| *byte != 0) {
                            return Err(LinearError::InvalidSource.into());
                        }
                    } else if valid < group {
                        for index in valid..group {
                            if read_code(codes, index, bits) != 0 {
                                return Err(LinearError::InvalidSource.into());
                            }
                        }
                    }
                }
            }
        }
        _ => return Err(LinearError::UnsupportedEncoding.into()),
    }
    Ok(())
}

fn prepare_tile(
    device: &Device,
    input_bytes: &[u8],
    matrix: &Matrix,
    tile_rows: usize,
) -> Result<(MetalBuffer, MetalBuffer, MetalBuffer, GemvDispatch), GemvError> {
    let columns = matrix.columns();
    let columns_u32 = u32::try_from(columns).map_err(|_| LinearError::InvalidDimensions)?;
    let rows_u32 = u32::try_from(tile_rows).map_err(|_| LinearError::InvalidDimensions)?;
    let stride_u32 =
        u32::try_from(matrix.row_stride()).map_err(|_| LinearError::InvalidTilePlan)?;
    let (encoding, group) = match matrix.encoding() {
        Encoding::Bf16 => (GemvEncoding::Bf16, 0_u32),
        Encoding::Affine { bits, group } => {
            let encoding = match bits {
                2 => GemvEncoding::Affine2,
                3 => GemvEncoding::Affine3,
                4 => GemvEncoding::Affine4,
                6 => GemvEncoding::Affine6,
                _ => return Err(LinearError::UnsupportedEncoding.into()),
            };
            (encoding, u32::from(*group))
        }
        _ => return Err(LinearError::UnsupportedEncoding.into()),
    };
    let bits = encoding.bits();
    let input_size = columns
        .checked_mul(4)
        .ok_or(LinearError::InvalidDimensions)?;
    if input_bytes.len() != input_size {
        return Err(LinearError::InvalidDimensions.into());
    }
    let input = device.create_buffer(input_size as u64, input_bytes)?;
    let output_words = tile_rows
        .checked_add(OUTPUT_GUARD_WORDS)
        .ok_or(LinearError::InvalidTilePlan)?;
    let output_size = output_words
        .checked_mul(4)
        .ok_or(LinearError::InvalidTilePlan)?;
    let output = device.create_buffer(output_size as u64, &[])?;
    let mut guard_bytes = [0_u8; OUTPUT_GUARD_WORDS * 4];
    for guard in 0..OUTPUT_GUARD_WORDS {
        guard_bytes[guard * 4..guard * 4 + 4].copy_from_slice(&OUTPUT_GUARD_BITS.to_le_bytes());
    }
    device.write_buffer(&output, (tile_rows * 4) as u64, &guard_bytes)?;
    let dispatch = GemvDispatch {
        rows: rows_u32,
        columns: columns_u32,
        row_stride: stride_u32,
        group,
        encoding,
    };
    let mut params_bytes = Vec::with_capacity(20);
    for value in [
        dispatch.rows,
        dispatch.columns,
        dispatch.row_stride,
        dispatch.group,
        bits,
    ] {
        params_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let params = device.create_buffer(20, &params_bytes)?;
    Ok((input, output, params, dispatch))
}

struct TileSetup<'a, 'b> {
    matrix: &'a Matrix,
    source: &'b dyn MatrixSource,
    input_bytes: &'b [u8],
}

fn submit_tile<'a>(
    device: &'a Device,
    slots: &mut UploadSlots,
    setup: &TileSetup<'_, '_>,
    host_tile: &mut [u8],
    first_row: usize,
    tile_rows: usize,
) -> Result<PendingTile<'a>, GemvError> {
    let matrix = setup.matrix;
    let source = setup.source;
    let input_bytes = setup.input_bytes;
    let bytes = tile_rows
        .checked_mul(matrix.row_stride())
        .ok_or(LinearError::InvalidTilePlan)?;
    source
        .read_rows(matrix, first_row, &mut host_tile[..bytes])
        .map_err(GemvError::Linear)?;
    validate_tile(matrix, &host_tile[..bytes])?;
    let (input, output, params, dispatch) = prepare_tile(device, input_bytes, matrix, tile_rows)?;
    let (slot_index, weight_buffer) = slots.acquire()?;
    if let Err(error) = slots.upload(device, &weight_buffer, &host_tile[..bytes]) {
        let _ = slots.release(slot_index, weight_buffer);
        return Err(error.into());
    }
    let batch = GemvBatch {
        weights: weight_buffer,
        input,
        output,
        params,
        dispatch,
    };
    let ticket = match device.queue().submit_gemv_recover(batch) {
        Ok(ticket) => ticket,
        Err((error, batch)) => {
            let _ = slots.release(slot_index, batch.weights);
            return Err(error.into());
        }
    };
    Ok(PendingTile {
        slot_index,
        first_row,
        rows: tile_rows,
        ticket,
    })
}

fn process_tile(
    device: &Device,
    slots: &mut UploadSlots,
    output_values: &mut [f32],
    tile: PendingTile<'_>,
) -> Result<usize, GemvError> {
    let PendingTile {
        slot_index,
        first_row,
        rows,
        ticket,
    } = tile;
    let GemvLeases {
        weights,
        input: input_lease,
        output: output_lease,
        params: params_lease,
    } = ticket.wait().map_err(GemvError::Metal)?;
    slots.release(slot_index, weights)?;
    let output_bytes = device.read_buffer(&output_lease)?;
    let expected_output = (rows + OUTPUT_GUARD_WORDS)
        .checked_mul(4)
        .ok_or(LinearError::InvalidTilePlan)?;
    if output_bytes.len() != expected_output {
        return Err(GemvError::Metal(MetalError::Backend(String::from(
            "GEMV output readback size mismatch",
        ))));
    }
    for guard in 0..OUTPUT_GUARD_WORDS {
        let offset = (rows + guard) * 4;
        let bits = u32::from_le_bytes([
            output_bytes[offset],
            output_bytes[offset + 1],
            output_bytes[offset + 2],
            output_bytes[offset + 3],
        ]);
        if bits != OUTPUT_GUARD_BITS {
            return Err(GemvError::Metal(MetalError::Backend(String::from(
                "GEMV output guard was overwritten",
            ))));
        }
    }
    for row in 0..rows {
        let offset = row * 4;
        output_values[first_row + row] = f32::from_le_bytes([
            output_bytes[offset],
            output_bytes[offset + 1],
            output_bytes[offset + 2],
            output_bytes[offset + 3],
        ]);
    }
    drop(input_lease);
    drop(params_lease);
    drop(output_lease);
    Ok(rows)
}

fn drain_pending<'a, I>(
    device: &Device,
    slots: &mut UploadSlots,
    pending: I,
) -> Result<(), GemvError>
where
    I: IntoIterator<Item = PendingTile<'a>>,
{
    for tile in pending {
        let PendingTile {
            slot_index, ticket, ..
        } = tile;
        if let Ok(leases) = ticket.wait() {
            let _ = slots.release(slot_index, leases.weights);
            drop(leases.input);
            drop(leases.output);
            drop(leases.params);
        }
    }
    let _ = device;
    Ok(())
}
