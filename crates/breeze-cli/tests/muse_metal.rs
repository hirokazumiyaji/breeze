#![cfg(target_os = "macos")]

use breeze_cli::muse_metal::AffineMatrix;
use breeze_core::linear::Activations;
use breeze_core::quant::{Encoding, unpack_row};
use breeze_metal::GemvExecutor;
use breeze_models::muse_glimmer::weights::MuseMatrix;

#[test]
fn affine4_conversion_runs_metal_gemv() {
    let rows = 64_usize;
    let columns = 256_usize;
    let mut values = Vec::with_capacity(rows * columns);
    for index in 0..rows * columns {
        values.push((((index * 37) % 101) as f32 - 50.0) / 100.0);
    }
    let source = MuseMatrix::dense(values);
    let affine = AffineMatrix::from_muse(&source, rows, columns).expect("affine conversion");
    assert_eq!(
        affine.byte_len(),
        rows * affine.matrix().expect("matrix").row_stride()
    );
    let mut input = vec![0.0_f32; columns];
    for (index, value) in input.iter_mut().enumerate() {
        *value = ((index % 17) as f32 - 8.0) / 16.0;
    }
    let mut expected = vec![0.0_f32; rows];
    let encoding = Encoding::affine4();
    let row_stride = encoding.row_bytes(columns).expect("row stride");
    let mut row_values = vec![0.0_f32; columns];
    for (row, target) in expected.iter_mut().enumerate() {
        let start = row * row_stride;
        unpack_row(
            &affine.bytes()[start..start + row_stride],
            columns,
            Encoding::affine4(),
            &mut row_values,
        )
        .expect("unpack affine row");
        *target = row_values
            .iter()
            .zip(input.iter())
            .map(|(w, x)| w * x)
            .sum();
    }
    let mut input_host = input;
    let mut output = vec![0.0_f32; rows];
    let mut executor = GemvExecutor::open(256 * 1024).expect("open Metal executor");
    let matrix = affine.matrix().expect("matrix");
    executor
        .linear(
            &matrix,
            &affine.source(),
            &Activations::new(&mut input_host),
            &mut Activations::new(&mut output),
        )
        .expect("metal linear");
    for (got, want) in output.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
    let mut resident = executor
        .load_resident(&matrix, &affine.source())
        .expect("resident upload");
    let mut resident_output = vec![0.0_f32; rows];
    executor
        .linear_resident(&mut resident, &input_host, &mut resident_output)
        .expect("resident metal linear");
    for (got, want) in resident_output.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
}
