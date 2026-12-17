use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use breeze_cli::linear::ShardMatrixSource;
use breeze_cli::shards::Shard;
use breeze_core::linear::{LinearError, Matrix, MatrixSource};
use breeze_core::quant::Encoding;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "breeze-cli-linear-{name}-{}-{nonce}",
            process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn shard_matrix_source_reads_bounded_row_windows() {
    let temp = TempDir::new("shard");
    let header = "{\"x\":{\"dtype\":\"BF16\",\"shape\":[2,10],\"data_offsets\":[0,40]}}";
    let payload: Vec<u8> = (0_u8..40).collect();
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&payload);
    let shard_path = temp.path.join("model.safetensors");
    fs::write(&shard_path, file).expect("write shard");
    let shard = Shard::open(&shard_path).expect("open shard");
    let matrix = Matrix::new(2, 10, Encoding::Bf16).expect("matrix");
    let source = ShardMatrixSource::new(&shard, 0, &matrix);
    let mut both_rows = [0_u8; 40];
    source
        .read_rows(&matrix, 0, &mut both_rows)
        .expect("read both rows");
    assert_eq!(both_rows, payload.as_slice());
    let mut first_row = [0_u8; 20];
    source
        .read_rows(&matrix, 0, &mut first_row)
        .expect("read first row");
    assert_eq!(first_row, &payload[..20]);
    let mut second_row = [0_u8; 20];
    source
        .read_rows(&matrix, 1, &mut second_row)
        .expect("read second row");
    assert_eq!(second_row, &payload[20..]);
    let wrong = Matrix::new(2, 10, Encoding::Bf16).expect("matrix");
    assert_eq!(
        source.read_rows(&wrong, 2, &mut first_row),
        Err(LinearError::InvalidSource)
    );
    assert_eq!(
        source.read_rows(&wrong, 0, &mut [0_u8; 3]),
        Err(LinearError::InvalidSource)
    );
    let confused =
        Matrix::new(2, 10, Encoding::Affine { bits: 4, group: 32 }).expect("affine matrix");
    assert_eq!(
        source.read_rows(&confused, 0, &mut first_row),
        Err(LinearError::InvalidSource)
    );
}
