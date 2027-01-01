//! Turns pictures into embeddings for Muse.

use std::iter;
use std::path::Path;

use breeze_core::quant::{bf16_to_f32, f32_to_f16};
use breeze_models::ModelError;
use breeze_msl::Weights;

use super::{
    Gpu, binding, compute_layout, create_buffer, f32_bytes, make_bind_group, module_pipeline,
    open_gpu, record_pass, storage_entry, uniform_buffer, uniform_entry, upload_f32,
};
use crate::backend::BackendError;
use crate::muse_backend::map_layers;
use crate::muse_gguf::{GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GgufFile};

#[cfg(test)]
mod tests;

/// The channels of a patch, which the kernels expect.
const HIDDEN: usize = 1536;
const HEADS: usize = 16;
/// Half of the pairs of channels of a head turn by the column of a patch, the others
/// by its row.
const PAIRS: usize = HIDDEN / HEADS / 4;
/// How many patches a window has across and down. The encoder knows as many positions.
const WINDOW: usize = 32;
/// How many pixels a patch has across and down.
const PATCH: usize = 14;
/// The values of the pixels of a patch.
const PIXELS: usize = 3 * PATCH * PATCH;
/// The rows and the tokens of a product come in tiles of this size.
const TILE: usize = 64;
/// How many patches the wide projections take at a time, which bounds their memory.
const CHUNK: usize = 2048;
/// The binding of the parameters. Metal numbers the buffers in the order of bindings.
const PARAMS: u32 = 7;

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

struct Kernels {
    gpu: Gpu,
    /// For FP16 weights, Q4_1 and Q8_0.
    products: [Kernel; 3],
    attention: Kernel,
    begin: Kernel,
    norm: Kernel,
    split: Kernel,
    add: Kernel,
    gelu: Kernel,
    merge: Kernel,
}

impl Kernels {
    fn new(gpu: Gpu) -> Self {
        let device = &gpu.device;
        let kernel = |shader: &wgpu::ShaderModule, entry, inputs| {
            let mut entries = Vec::from_iter((0..inputs).map(|i| storage_entry(i, true)));
            entries.extend([storage_entry(inputs, false), uniform_entry(PARAMS)]);
            let layout = compute_layout(device, &entries);
            Kernel {
                pipeline: module_pipeline(device, shader, entry, &layout),
                layout,
            }
        };
        let attention = breeze_msl::window_attention(device);
        let steps = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-vision"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/vision.wgsl").into()),
        });
        Self {
            products: [Weights::Half, Weights::Q4_1, Weights::Q8_0]
                .map(|weights| kernel(&breeze_msl::prefill(device, &weights), "prefill", 2)),
            attention: kernel(&attention, "window_attention", 4),
            begin: kernel(&steps, "begin", 4),
            norm: kernel(&steps, "norm", 2),
            split: kernel(&steps, "split", 4),
            add: kernel(&steps, "add", 2),
            gelu: kernel(&steps, "gelu", 2),
            merge: kernel(&steps, "merge", 3),
            gpu,
        }
    }

    fn buffer(&self, size: usize, data: &[u8]) -> wgpu::Buffer {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::MAP_READ;
        create_buffer(&self.gpu.device, &self.gpu.queue, size, usage, data)
    }

    /// `buffers` are the inputs of the kernel and then its output.
    fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        kernel: &Kernel,
        buffers: &[wgpu::BufferSlice<'_>],
        params: &[usize],
        groups: [usize; 2],
    ) {
        let Gpu { device, queue } = &self.gpu;
        let mut values = [0; 4];
        for (value, param) in values.iter_mut().zip(params) {
            *value = *param as u32;
        }
        let params = uniform_buffer(device, queue, &values);
        let entries = (0..).zip(buffers);
        let entries = entries.map(|(binding, &buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.into(),
        });
        let entries = Vec::from_iter(entries.chain([binding(PARAMS, &params)]));
        let bind = make_bind_group(device, &kernel.layout, &entries);
        let [columns, rows] = groups.map(|count| count as u32);
        record_pass(pass, &kernel.pipeline, &bind, columns, rows);
    }

    fn product(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        matrix: &Matrix,
        input: wgpu::BufferSlice<'_>,
        output: wgpu::BufferSlice<'_>,
        tokens: usize,
    ) {
        self.record(
            pass,
            &self.products[matrix.kernel],
            &[matrix.weights.slice(..), input, output],
            &[matrix.columns, matrix.rows],
            [matrix.rows / TILE, tokens.div_ceil(TILE)],
        );
    }

    /// Lets each patch see its window or the whole picture.
    fn attend(&self, pass: &mut wgpu::ComputePass<'_>, patches: &Patches, everywhere: bool) {
        let count = patches.places.len();
        let [q, k, v] = patches.qkv.each_ref().map(|buffer| buffer.slice(..));
        let windows = patches.windows[usize::from(everywhere)].slice(..);
        let buffers = [q, k, v, windows, patches.packed.slice(..)];
        let groups = [count / 32, HEADS];
        self.record(pass, &self.attention, &buffers, &[count], groups);
    }
}

struct Matrix {
    kernel: usize,
    weights: wgpu::Buffer,
    /// The kernel after the product adds it.
    bias: wgpu::Buffer,
    columns: usize,
    rows: usize,
}

impl Matrix {
    /// Takes rows of FP16 values or of GGML blocks.
    fn new(
        gpu: &Gpu,
        weights: &Weights,
        [columns, rows]: [usize; 2],
        bytes: &[u8],
        bias: &[f32],
    ) -> Self {
        let (kernel, parts): (_, &[usize]) = match weights {
            Weights::Half => (0, &[16; 4]),
            Weights::Q4_1 => (1, &[4, 16]),
            Weights::Q8_0 => (2, &[2, 32]),
        };
        let weights = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("breeze-vision-weights"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE,
            mapped_at_creation: true,
        });
        let mut mapped = weights.slice(..).get_mapped_range_mut();
        let blocks = columns / 32;
        for (index, block) in bytes.chunks_exact(parts.iter().sum()).enumerate() {
            let (row, column) = (index / blocks, index % blocks);
            let tile = (row / TILE * blocks + column) * TILE * block.len();
            let mut start = 0;
            for size in parts {
                let at = tile + start * TILE + row % TILE * size;
                mapped[at..at + size].copy_from_slice(&block[start..start + size]);
                start += size;
            }
        }
        drop(mapped);
        weights.unmap();
        Self {
            kernel,
            weights,
            bias: upload_f32(&gpu.device, &gpu.queue, bias),
            columns,
            rows,
        }
    }
}

struct Layer {
    /// The norms ahead of the attention and of the wide projections. Their scales are
    /// followed by their biases.
    norms: [wgpu::Buffer; 2],
    qkv: [Matrix; 3],
    out: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Layer {
    fn record(
        &self,
        kernels: &Kernels,
        pass: &mut wgpu::ComputePass<'_>,
        patches: &Patches,
        everywhere: bool,
    ) {
        let count = patches.places.len();
        let each = [count, 1];
        let [hidden, packed, projected, wide, wide_packed] = [
            &patches.hidden,
            &patches.packed,
            &patches.projected,
            &patches.wide,
            &patches.wide_packed,
        ]
        .map(|buffer| buffer.slice(..));
        let norm = |pass: &mut wgpu::ComputePass<'_>, factors: &wgpu::Buffer| {
            let buffers = [hidden, factors.slice(..), packed];
            kernels.record(pass, &kernels.norm, &buffers, &[], each);
        };
        let add = |pass: &mut wgpu::ComputePass<'_>, matrix: &Matrix| {
            let buffers = [projected, matrix.bias.slice(..), hidden];
            kernels.record(pass, &kernels.add, &buffers, &[], each);
        };

        norm(pass, &self.norms[0]);
        for (part, matrix) in self.qkv.iter().enumerate() {
            kernels.product(pass, matrix, packed, projected, count);
            let buffers = [
                projected,
                matrix.bias.slice(..),
                patches.place_buffer.slice(..),
                patches.turns.slice(..),
                patches.qkv[part].slice(..),
            ];
            let turns = part < 2;
            let params = [count, usize::from(turns)];
            kernels.record(pass, &kernels.split, &buffers, &params, each);
        }
        kernels.attend(pass, patches, everywhere);
        kernels.product(pass, &self.out, packed, projected, count);
        add(pass, &self.out);

        norm(pass, &self.norms[1]);
        for first in (0..count).step_by(CHUNK) {
            let tokens = CHUNK.min(count - first);
            let start = (first * HIDDEN) as u64;
            let input = patches.packed.slice(start * 2..);
            kernels.product(pass, &self.up, input, wide, tokens);
            let buffers = [wide, self.up.bias.slice(..), wide_packed];
            let params = [self.up.rows];
            kernels.record(pass, &kernels.gelu, &buffers, &params, [tokens, 1]);
            let output = patches.projected.slice(start * 4..);
            kernels.product(pass, &self.down, wide_packed, output, tokens);
        }
        add(pass, &self.down);
    }
}

/// The patches of a picture on their way through the encoder.
struct Patches {
    /// The column and the row of each patch, window by window. Every window ends with
    /// a whole tile, whose empty places lie below the picture.
    places: Vec<[usize; 2]>,
    place_buffer: wgpu::Buffer,
    /// The cosine and the sine of each pair of channels for each column or row.
    turns: wgpu::Buffer,
    /// What each tile sees in layers with windows and in the others.
    windows: [wgpu::Buffer; 2],
    hidden: wgpu::Buffer,
    qkv: [wgpu::Buffer; 3],
    /// The input of a product and its output.
    packed: wgpu::Buffer,
    projected: wgpu::Buffer,
    wide: wgpu::Buffer,
    wide_packed: wgpu::Buffer,
}

impl Patches {
    fn new(kernels: &Kernels, [columns, rows]: [usize; 2], wide: usize) -> Self {
        let (mut places, mut windows) = (Vec::new(), Vec::new());
        for top in (0..rows).step_by(WINDOW) {
            for left in (0..columns).step_by(WINDOW) {
                let start = places.len();
                for y in top..rows.min(top + WINDOW) {
                    places.extend((left..columns.min(left + WINDOW)).map(|x| [x, y]));
                }
                let end = places.len();
                places.resize(end.next_multiple_of(TILE), [0, rows]);
                let tiles = [start, places.len()].map(|place| place / TILE);
                windows.extend((start..end).step_by(TILE).map(|first| {
                    let real = TILE.min(end - first);
                    [tiles[0], tiles[1], real, 0]
                }));
            }
        }
        let everywhere = windows
            .iter()
            .map(|&[_, _, real, _]| [0, windows.len(), real, 0]);
        let everywhere = Vec::from_iter(everywhere);
        let turns = (1..=columns.max(rows + 1)).flat_map(|place| {
            (0..PAIRS).flat_map(move |pair| {
                let rate = 10_000_f64.powf(-(pair as f64) / PAIRS as f64);
                let (sin, cos) = (place as f64 * rate).sin_cos();
                [cos as f32, sin as f32]
            })
        });
        let turns = f32_bytes(&Vec::from_iter(turns));
        let indices = |values: &[usize]| {
            let bytes = values
                .iter()
                .flat_map(|&value| (value as u32).to_le_bytes());
            let bytes = Vec::from_iter(bytes);
            kernels.buffer(bytes.len(), &bytes)
        };
        let count = places.len();
        let chunk = count.min(CHUNK);
        let empty = |size| kernels.buffer(size, &[]);
        Self {
            place_buffer: indices(places.as_flattened()),
            turns: kernels.buffer(turns.len(), &turns),
            windows: [&windows, &everywhere].map(|windows| indices(windows.as_flattened())),
            hidden: empty(count * HIDDEN * 4),
            qkv: [(); 3].map(|()| empty(count * HIDDEN * 2)),
            packed: empty(count * HIDDEN * 2),
            projected: empty(count * HIDDEN * 4),
            wide: empty(chunk * wide * 4),
            wide_packed: empty(chunk * wide * 2),
            places,
        }
    }
}

/// Reads the tensors of the encoder into buffers.
struct Loader<'a> {
    file: GgufFile,
    gpu: &'a Gpu,
}

impl Loader<'_> {
    fn matrix(&self, name: &str, shape: [usize; 2], bias: &[f32]) -> Result<Matrix, BackendError> {
        let [columns, rows] = shape;
        let name = format!("{name}.weight");
        let matrix = self.file.matrix(&name, rows, columns, None)?;
        let bytes = matrix.bytes(0..rows)?;
        let is_whole = columns.is_multiple_of(32) && rows.is_multiple_of(TILE);
        let (weights, bytes) = match matrix.kind {
            GGML_TYPE_Q4_1 if is_whole => (Weights::Q4_1, bytes),
            GGML_TYPE_Q8_0 if is_whole => (Weights::Q8_0, bytes),
            GGML_TYPE_BF16 if is_whole => {
                let values = bytes.as_chunks::<2>().0.iter();
                let values = values.map(|&bits| bf16_to_f32(u16::from_le_bytes(bits)));
                (Weights::Half, halves(values).collect())
            }
            _ => return Err(BackendError::Model(ModelError::InvalidTensor)),
        };
        Ok(Matrix::new(self.gpu, &weights, shape, &bytes, bias))
    }

    /// The sum of the matrices for two frames, because both show the picture.
    fn patches(&self) -> Result<Matrix, BackendError> {
        let frame = |name| self.file.f32_values(name, PIXELS * HIDDEN);
        let [first, second] = ["v.patch_embd.weight", "v.patch_embd.weight.1"].map(frame);
        let (first, second) = (first?, second?);
        let columns = PIXELS.next_multiple_of(32);
        let mut bytes = Vec::with_capacity(columns * HIDDEN * 2);
        for (first, second) in first.chunks(PIXELS).zip(second.chunks(PIXELS)) {
            let row = first.iter().zip(second).map(|(a, b)| a + b);
            bytes.extend(halves(row.chain(iter::repeat(0.0)).take(columns)));
        }
        let (shape, bias) = ([columns, HIDDEN], [0.0; HIDDEN]);
        Ok(Matrix::new(self.gpu, &Weights::Half, shape, &bytes, &bias))
    }

    fn norm(&self, name: &str) -> Result<wgpu::Buffer, BackendError> {
        let mut factors = self.file.f32_values(&format!("{name}.weight"), HIDDEN)?;
        factors.extend(self.file.f32_values(&format!("{name}.bias"), HIDDEN)?);
        Ok(upload_f32(&self.gpu.device, &self.gpu.queue, &factors))
    }

    fn layer(&self, index: usize, wide: usize) -> Result<Layer, BackendError> {
        let matrix = |name, shape: [usize; 2]| {
            let name = format!("v.blk.{index}.{name}");
            let bias = self.file.f32_values(&format!("{name}.bias"), shape[1])?;
            self.matrix(&name, shape, &bias)
        };
        let square = |name| matrix(name, [HIDDEN, HIDDEN]);
        let norm = |name| self.norm(&format!("v.blk.{index}.{name}"));
        Ok(Layer {
            norms: [norm("ln1")?, norm("ln2")?],
            qkv: [square("attn_q")?, square("attn_k")?, square("attn_v")?],
            out: square("attn_out")?,
            up: matrix("ffn_up", [HIDDEN, wide])?,
            down: matrix("ffn_down", [wide, HIDDEN])?,
        })
    }
}

/// The encoder of pictures that comes with Muse.
pub(super) struct Vision {
    kernels: Kernels,
    patches: Matrix,
    positions: wgpu::Buffer,
    /// The norms of all layers together: ahead of the first and after the last.
    norms: [wgpu::Buffer; 2],
    layers: Vec<Layer>,
    /// Channels of the wide projections in the layers.
    wide: usize,
    /// Turns 2 by 2 patches into an embedding.
    adapter: [Matrix; 3],
}

impl Vision {
    /// Embeddings have `width` channels.
    pub(super) fn load(path: &Path, width: usize) -> Result<Self, BackendError> {
        let kernels = Kernels::new(open_gpu(true)?);
        let gpu = &kernels.gpu;
        let file = GgufFile::open(path)?;
        let loader = Loader { file, gpu };
        let layers = loader.file.number("clip.vision.block_count")?;
        let wide = loader.file.number("clip.vision.feed_forward_length")?;
        let positions = loader
            .file
            .f32_values("v.position_embd.weight", WINDOW * WINDOW * HIDDEN)?;
        let [_, middle] = loader.file.shape("mm.0.weight")?;
        let adapter = |name, shape: [usize; 2]| loader.matrix(name, shape, &vec![0.0; shape[1]]);
        Ok(Self {
            patches: loader.patches()?,
            positions: upload_f32(&gpu.device, &gpu.queue, &positions),
            norms: [loader.norm("v.pre_ln")?, loader.norm("v.post_ln")?],
            layers: map_layers(0..layers, |index| loader.layer(index, wide))?,
            wide,
            adapter: [
                adapter("mm.0", [4 * HIDDEN, middle])?,
                adapter("mm.1", [middle, middle])?,
                adapter("mm.2", [middle, width])?,
            ],
            kernels,
        })
    }

    /// Returns an embedding for each 28 by 28 pixels, row by row. A pixel has a value
    /// for red, green and blue, and `tokens` counts the embeddings across and down.
    pub(super) fn encode(
        &self,
        pixels: &[u8],
        tokens: [usize; 2],
    ) -> Result<Vec<f32>, BackendError> {
        let kernels = &self.kernels;
        let [columns, rows] = tokens.map(|count| 2 * count);
        let patches = Patches::new(kernels, [columns, rows], self.wide);
        let count = patches.places.len();
        let values: [u16; 256] =
            std::array::from_fn(|value| f32_to_f16((value as f32 / 255.0 - 0.5) / 0.5));
        let input = pack(self.patches.columns, count, |patch, column| {
            let [x, y] = patches.places[patch];
            let color = column / (PATCH * PATCH);
            let (down, across) = (column / PATCH % PATCH, column % PATCH);
            let pixel = (y * PATCH + down) * columns * PATCH + x * PATCH + across;
            // There are no pixels for the empty places, which lie below the picture.
            let value = pixels.get(pixel * 3 + color);
            value.map_or(0, |&value| values[usize::from(value)])
        });
        let input = kernels.buffer(input.len(), &input);
        kernels.gpu.submit(|pass| {
            let [input, projected, norm, places, positions, hidden] = [
                &input,
                &patches.projected,
                &self.norms[0],
                &patches.place_buffer,
                &self.positions,
                &patches.hidden,
            ]
            .map(|buffer| buffer.slice(..));
            kernels.product(pass, &self.patches, input, projected, count);
            let buffers = [projected, norm, places, positions, hidden];
            kernels.record(pass, &kernels.begin, &buffers, &[columns, rows], [count, 1]);
        });
        for (index, layer) in self.layers.iter().enumerate() {
            let everywhere = index % 4 == 3 || index + 1 == self.layers.len();
            kernels
                .gpu
                .submit(|pass| layer.record(kernels, pass, &patches, everywhere));
        }

        let [first, second, last] = &self.adapter;
        let tokens = tokens[0] * tokens[1];
        let padded = tokens.next_multiple_of(TILE);
        let joined = kernels.buffer(padded * first.columns * 2, &[]);
        let middle = kernels.buffer(padded * first.rows * 4, &[]);
        let middle_packed = kernels.buffer(padded * first.rows * 2, &[]);
        let output = kernels.buffer(padded * last.rows * 4, &[]);
        kernels.gpu.submit(|pass| {
            let buffers = [
                &patches.hidden,
                &self.norms[1],
                &patches.place_buffer,
                &joined,
            ]
            .map(|buffer| buffer.slice(..));
            kernels.record(pass, &kernels.merge, &buffers, &[columns, rows], [count, 1]);
            let mut input = joined.slice(..);
            for matrix in [first, second] {
                kernels.product(pass, matrix, input, middle.slice(..), tokens);
                let buffers =
                    [&middle, &matrix.bias, &middle_packed].map(|buffer| buffer.slice(..));
                kernels.record(pass, &kernels.gelu, &buffers, &[matrix.rows], [tokens, 1]);
                input = middle_packed.slice(..);
            }
            kernels.product(pass, last, input, output.slice(..), tokens);
        });
        kernels.gpu.read(&output, (tokens * last.rows * 4) as u64)
    }
}

fn halves(values: impl Iterator<Item = f32>) -> impl Iterator<Item = u8> {
    values.flat_map(|value| f32_to_f16(value).to_le_bytes())
}

/// Puts FP16 values in the order in which a product reads its inputs.
fn pack(columns: usize, tokens: usize, value: impl Fn(usize, usize) -> u16) -> Vec<u8> {
    let mut bytes = vec![0; tokens.next_multiple_of(TILE) * columns * 2];
    for token in 0..tokens {
        for column in 0..columns {
            let element = token / 8 * columns + column / 8 * 8 + token % 8;
            let at = (element * 8 + column % 8) * 2;
            bytes[at..at + 2].copy_from_slice(&value(token, column).to_le_bytes());
        }
    }
    bytes
}
