//! Qwen4 linear operations and their portable execution contract.

pub use breeze_core::linear::{
    Activations, LinearError, LinearOps, Matrix, MatrixSource, TilePlan,
};

/// Run one linear operation through an execution adapter.
pub fn linear<E: LinearOps>(
    executor: &mut E,
    matrix: &Matrix,
    source: &dyn MatrixSource,
    input: &Activations<'_>,
    output: &mut Activations<'_>,
) -> Result<E::Ticket, E::Error> {
    executor.linear(matrix, source, input, output)
}
