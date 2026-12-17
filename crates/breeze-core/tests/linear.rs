use breeze_core::linear::{Activations, LinearError, Matrix};
use breeze_core::quant::Encoding;

#[test]
fn matrix_plans_validate_encodings_dimensions_and_tile_boundaries() {
    let matrix = Matrix::new(5, 65, Encoding::Bf16).expect("bf16 matrix");
    assert_eq!(matrix.row_stride(), 130);
    let plan = matrix.tile_plan(256).expect("tile plan");
    assert_eq!(plan.rows_per_tile(), 1);
    assert_eq!(plan.tiles(), 5);
    assert_eq!(plan.tile_bytes(), 130);
    assert_eq!(plan.total_transfer_bytes(), 650);

    let affine =
        Matrix::new(3, 65, Encoding::Affine { bits: 4, group: 32 }).expect("affine matrix");
    assert_eq!(affine.row_stride(), 60);
    let plan = affine.tile_plan(120).expect("affine tile plan");
    assert_eq!(plan.rows_per_tile(), 2);
    assert_eq!(plan.tiles(), 2);
    assert_eq!(plan.tile_bytes(), 120);
    assert_eq!(plan.total_transfer_bytes(), 180);

    assert_eq!(
        Matrix::new(1, 65, Encoding::Bf16)
            .expect("matrix")
            .tile_plan(100),
        Err(LinearError::RowTooLarge {
            row_bytes: 130,
            slot_bytes: 100,
        })
    );
    assert_eq!(
        Matrix::new(0, 4, Encoding::Bf16),
        Err(LinearError::InvalidDimensions)
    );
    assert_eq!(
        Matrix::new(1, 4, Encoding::I64),
        Err(LinearError::UnsupportedEncoding)
    );
    Matrix::new(1, 4, Encoding::Affine { bits: 2, group: 32 })
        .expect("two-bit affine matrix is supported");
    assert_eq!(
        Matrix::new(1, 4, Encoding::Affine { bits: 5, group: 32 }),
        Err(LinearError::UnsupportedEncoding)
    );

    let mut values = [1.0_f32, 2.0, 3.0];
    let mut activations = Activations::new(&mut values);
    assert_eq!(activations.len(), 3);
    assert_eq!(activations.as_slice(), &[1.0, 2.0, 3.0]);
    activations.as_mut_slice()[1] = 7.0;
    assert_eq!(activations.as_slice(), &[1.0, 7.0, 3.0]);
}
