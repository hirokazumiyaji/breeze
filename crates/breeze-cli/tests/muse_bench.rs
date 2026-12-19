use std::path::Path;

use breeze_cli::bench::run_command_with_hardware;
use breeze_cli::json::JsonValue;
use breeze_core::budget::{Bytes, Chip, Hardware};

fn hardware() -> Hardware {
    Hardware {
        physical_ram: Bytes::gib(32),
        chip: Chip::M2Pro,
        gpu_cores: None,
        unified_memory: true,
        metal_device: true,
        working_set_limit: None,
        max_buffer_bytes: None,
        max_binding_bytes: None,
    }
}

#[test]
fn breeze_bench_loads_tiny_muse_model_and_emits_record() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let arguments = vec![
        fixture.to_string_lossy().into_owned(),
        String::from("--prompt-len"),
        String::from("2"),
        String::from("--gen-len"),
        String::from("1"),
        String::from("--runs"),
        String::from("1"),
        String::from("--json"),
    ];
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command_with_hardware(&arguments, &hardware(), &mut stdout, &mut stderr);
    assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
    let text = String::from_utf8(stdout).expect("utf8");
    let line = text.lines().next().expect("bench line");
    let value = JsonValue::parse(line).expect("json record");
    let fields = value.as_object().expect("record object");
    assert_eq!(
        fields.get("status").and_then(JsonValue::as_str),
        Some("completed")
    );
    assert!(fields.get("timings").is_some() || fields.get("timestamps_ns").is_some());
}
