use breeze_core::linear::{Activations, LinearError, LinearOps, Matrix, MatrixSource};
use breeze_core::quant::Encoding;
use breeze_models::qwen4::linear::linear;

struct EmptySource;

impl MatrixSource for EmptySource {
    fn read_rows(
        &self,
        _matrix: &Matrix,
        _first_row: usize,
        _destination: &mut [u8],
    ) -> Result<(), LinearError> {
        Err(LinearError::InvalidSource)
    }
}

struct FakeExecutor {
    calls: usize,
}

impl LinearOps for FakeExecutor {
    type Ticket = usize;
    type Error = LinearError;

    fn linear(
        &mut self,
        matrix: &Matrix,
        _source: &dyn MatrixSource,
        input: &Activations<'_>,
        output: &mut Activations<'_>,
    ) -> Result<Self::Ticket, Self::Error> {
        self.calls += 1;
        if input.len() != matrix.columns() || output.len() != matrix.rows() {
            return Err(LinearError::InvalidActivations {
                expected: matrix.columns(),
                actual: input.len(),
            });
        }
        Ok(self.calls)
    }
}

#[test]
fn model_linear_contract_forwards_to_the_executor() {
    let matrix = Matrix::new(1, 3, Encoding::Bf16).expect("matrix");
    let source = EmptySource;
    let mut input_values = [1.0_f32, 2.0, 3.0];
    let mut output_values = [0.0_f32; 1];
    let mut executor = FakeExecutor { calls: 0 };
    let ticket = {
        let input = Activations::new(&mut input_values);
        let mut output = Activations::new(&mut output_values);
        linear(&mut executor, &matrix, &source, &input, &mut output).expect("forwarded operation")
    };
    assert_eq!(ticket, 1);
    assert_eq!(executor.calls, 1);
}
