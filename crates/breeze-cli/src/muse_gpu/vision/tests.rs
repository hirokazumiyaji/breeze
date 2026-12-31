use breeze_core::quant::{f16_to_f32, f32_to_f16};

use super::super::open_gpu;
use super::*;

fn random(seed: u32) -> impl FnMut() -> u8 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as u8
    }
}

fn random_values(count: usize, unit: f32, random: &mut impl FnMut() -> u8) -> Vec<f32> {
    Vec::from_iter((0..count).map(|_| (f32::from(random()) - 128.0) * unit))
}

/// A random matrix as rows of FP16 values or GGML blocks, and what they stand for.
struct Dense {
    weights: Weights,
    shape: [usize; 2],
    bytes: Vec<u8>,
    /// The places of the blocks that hold more than zeros, about two in each row. The
    /// reference is fast because they are few.
    blocks: Vec<(usize, [f32; 32])>,
}

impl Dense {
    fn random(
        weights: Weights,
        [columns, rows]: [usize; 2],
        random: &mut impl FnMut() -> u8,
    ) -> Self {
        let (mut bytes, mut blocks) = (Vec::new(), Vec::new());
        for index in 0..columns * rows / 32 {
            if usize::from(random()) * columns >= 256 * 2 * 32 {
                let size = match weights {
                    Weights::Half => 64,
                    Weights::Q4_1 => 20,
                    Weights::Q8_0 => 34,
                };
                bytes.resize(bytes.len() + size, 0);
                continue;
            }
            let mut half = |unit: f32| {
                let bits = f32_to_f16((f32::from(random()) - 128.0) * unit);
                bytes.extend(bits.to_le_bytes());
                f16_to_f32(bits)
            };
            let block = match weights {
                Weights::Half => std::array::from_fn(|_| half(1.0 / 1024.0)),
                Weights::Q4_1 => {
                    let (scale, lowest) = (half(1.0 / 8192.0), half(1.0 / 1024.0));
                    let codes: [u8; 16] = std::array::from_fn(|_| random());
                    bytes.extend(codes);
                    let code = |i: usize| codes[i % 16] >> (i / 16 * 4) & 15;
                    std::array::from_fn(|i| f32::from(code(i)) * scale + lowest)
                }
                Weights::Q8_0 => {
                    let scale = half(1.0 / 131_072.0);
                    let codes: [u8; 32] = std::array::from_fn(|_| random());
                    bytes.extend(codes);
                    codes.map(|code| f32::from(code as i8) * scale)
                }
            };
            blocks.push((index, block));
        }
        Self {
            weights,
            shape: [columns, rows],
            bytes,
            blocks,
        }
    }

    fn upload(&self, gpu: &Gpu) -> Matrix {
        Matrix::new(gpu, &self.weights, self.shape, &self.bytes)
    }

    fn apply(&self, inputs: &[f32]) -> Vec<f32> {
        let [columns, rows] = self.shape;
        let across = columns / 32;
        let mut outputs = Vec::new();
        for input in inputs.chunks(columns) {
            let mut output = vec![0.0; rows];
            for (index, block) in &self.blocks {
                output[index / across] += dot(block, &input[index % across * 32..][..32]);
            }
            outputs.extend(output);
        }
        outputs
    }
}

/// Without iterators, which would make unoptimized tests several times slower.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (mut sum, mut i) = (0.0, 0);
    while i < a.len() {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[test]
fn products_match_the_cpu() {
    let kernels = Kernels::new(open_gpu(true).unwrap());
    let ([columns, rows], tokens) = ([608, 192], 70);
    let mut random = random(17);
    let inputs = random_values(tokens * columns, 1.0 / 64.0, &mut random);
    let packed = pack(columns, tokens, |token, column| {
        f32_to_f16(inputs[token * columns + column])
    });
    let input = kernels.buffer(packed.len(), &packed);
    let output = kernels.buffer(128 * rows * 4, &[]);
    for weights in [Weights::Half, Weights::Q4_1, Weights::Q8_0] {
        let dense = Dense::random(weights, [columns, rows], &mut random);
        let matrix = dense.upload(&kernels.gpu);
        kernels.gpu.submit(|pass| {
            kernels.product(pass, &matrix, input.slice(..), output.slice(..), tokens);
        });
        let size = (tokens * rows * 4) as u64;
        let actual = kernels.gpu.read(&output, size).unwrap();
        for (actual, expected) in actual.iter().zip(dense.apply(&inputs)) {
            assert!((actual - expected).abs() < 1e-2, "{actual} vs {expected}");
        }
    }
}

/// What the heads answer to patches at these places, without tiles.
fn attention([q, k, v]: [&[f32]; 3], places: &[[usize; 2]], everywhere: bool) -> Vec<f32> {
    let window = |patch: usize| places[patch].map(|place| place / 32);
    let mut answers = vec![0.0; q.len()];
    for (i, answer) in answers.chunks_mut(96).enumerate() {
        let (patch, head) = (i / 16, i % 16);
        let query = &q[i * 96..][..96];
        let seen = (0..places.len())
            .filter(|&other| everywhere || window(other) == window(patch))
            .map(|other| (other * 16 + head) * 96);
        let weights = Vec::from_iter(seen.map(|at| {
            let score = dot(query, &k[at..at + 96]) / 96_f32.sqrt();
            (at, score.exp())
        }));
        let total: f32 = weights.iter().map(|(_, weight)| weight).sum();
        for (at, weight) in weights {
            for (answer, value) in answer.iter_mut().zip(&v[at..at + 96]) {
                *answer += value * weight / total;
            }
        }
    }
    answers
}

#[test]
fn patches_see_their_window_or_the_whole_picture() {
    let kernels = Kernels::new(open_gpu(true).unwrap());
    let [columns, rows] = [34, 4];
    let patches = Patches::new(&kernels, [columns, rows]);
    let count = patches.places.len();
    assert_eq!(count, 3 * TILE);
    let mut random = random(19);
    let places = Vec::from_iter((0..columns * rows).map(|i| [i % columns, i / columns]));
    let qkv = [(); 3].map(|()| random_values(places.len() * HIDDEN, 1.0 / 64.0, &mut random));
    for (values, buffer) in qkv.iter().zip(&patches.qkv) {
        let halves = (0..count * HIDDEN).flat_map(|i| {
            let (head, [x, y]) = (i / (count * 96), patches.places[i / 96 % count]);
            let channel = head * 96 + i % 96;
            // Nobody may see the empty places.
            let empty = 8.0;
            let value = values.get((y * columns + x) * HIDDEN + channel);
            f32_to_f16(*value.unwrap_or(&empty)).to_le_bytes()
        });
        let halves = Vec::from_iter(halves);
        kernels.gpu.queue.write_buffer(buffer, 0, &halves);
    }
    for everywhere in [false, true] {
        let expected = attention(
            qkv.each_ref().map(|values| &values[..]),
            &places,
            everywhere,
        );
        kernels
            .gpu
            .submit(|pass| kernels.attend(pass, &patches, everywhere));
        let size = patches.packed.size();
        let actual = kernels
            .gpu
            .read_bytes(&patches.packed, size, |bytes| Vec::from(bytes));
        let actual = actual.unwrap();
        let actual = actual.as_chunks::<2>().0;
        for (token, &[x, y]) in patches.places.iter().enumerate() {
            let expected = expected.chunks(HIDDEN).nth(y * columns + x);
            for (column, expected) in expected.into_iter().flatten().enumerate() {
                let element = token / 8 * HIDDEN + column / 8 * 8 + token % 8;
                let actual = f16_to_f32(u16::from_le_bytes(actual[element * 8 + column % 8]));
                let difference = (actual - expected).abs();
                assert!(
                    difference < 1e-2,
                    "{everywhere} {x} {y}: {actual} vs {expected}"
                );
            }
        }
    }
}
