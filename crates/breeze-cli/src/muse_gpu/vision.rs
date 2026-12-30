//! Turns pictures into embeddings for Muse.

use breeze_msl::Weights;

use super::{
    Gpu, binding, compute_layout, create_buffer, make_bind_group, module_pipeline, record_pass,
    storage_entry, uniform_buffer, uniform_entry,
};

#[cfg(test)]
mod tests;

/// The rows and the tokens of a product come in tiles of this size.
const TILE: usize = 64;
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
        Self {
            products: [Weights::Half, Weights::Q4_1, Weights::Q8_0]
                .map(|weights| kernel(&breeze_msl::prefill(device, &weights), "prefill", 2)),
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
}

struct Matrix {
    kernel: usize,
    weights: wgpu::Buffer,
    columns: usize,
    rows: usize,
}

impl Matrix {
    /// Takes rows of FP16 values or of GGML blocks.
    fn new(gpu: &Gpu, weights: &Weights, [columns, rows]: [usize; 2], bytes: &[u8]) -> Self {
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
            columns,
            rows,
        }
    }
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
