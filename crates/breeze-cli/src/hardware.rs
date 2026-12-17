//! Host hardware inventory used to construct pure admission inputs.

use std::fmt;
#[cfg(target_os = "macos")]
use std::process::Command;

use breeze_core::budget::{Bytes, Chip, Hardware};

/// Hardware discovery failures.
#[derive(Debug, PartialEq, Eq)]
pub enum HardwareError {
    UnsupportedPlatform,
    CommandFailed(&'static str),
    InvalidMemorySize,
    InvalidOutput,
}

impl fmt::Display for HardwareError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => formatter.write_str("hardware discovery requires macOS"),
            Self::CommandFailed(command) => {
                write!(formatter, "hardware command failed: {command}")
            }
            Self::InvalidMemorySize => {
                formatter.write_str("hw.memsize is not a positive byte count")
            }
            Self::InvalidOutput => {
                formatter.write_str("hardware command output is not valid UTF-8")
            }
        }
    }
}

impl std::error::Error for HardwareError {}

/// Parse `sysctl -n hw.memsize` output.
pub fn parse_memory_size(text: &str) -> Result<Bytes, HardwareError> {
    let trimmed = text.trim();
    let bytes = trimmed
        .parse::<u64>()
        .map_err(|_| HardwareError::InvalidMemorySize)?;
    if bytes == 0 {
        return Err(HardwareError::InvalidMemorySize);
    }
    Ok(Bytes::new(bytes))
}

/// Parse the chip family from the CPU brand string.
pub fn parse_chip(text: &str) -> Chip {
    let trimmed = text.trim();
    if trimmed.contains("M2 Pro") {
        Chip::M2Pro
    } else if trimmed.contains("M3 Max") {
        Chip::M3Max
    } else {
        Chip::Other
    }
}

/// Parse the GPU core count from `system_profiler SPDisplaysDataType` output.
pub fn parse_gpu_cores(text: &str) -> Option<u16> {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Total Number of Cores:")
            && let Ok(cores) = rest.trim().parse::<u16>()
            && cores > 0
        {
            return Some(cores);
        }
    }
    None
}

/// Parse whether a Metal device is reported by the displays inventory.
pub fn parse_metal_support(text: &str) -> bool {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Metal Support:") {
            let value = rest.trim();
            let positive = value
                .get(..5)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("metal"))
                || value.eq_ignore_ascii_case("yes")
                || value.eq_ignore_ascii_case("supported");
            if positive {
                return true;
            }
        }
    }
    false
}

/// Construct hardware from captured command outputs.
pub fn hardware_from_inventory(
    memsize: &str,
    brand: &str,
    machine: &str,
    displays: &str,
) -> Result<Hardware, HardwareError> {
    let physical_ram = parse_memory_size(memsize)?;
    let chip = parse_chip(brand);
    let gpu_cores = parse_gpu_cores(displays);
    let unified_memory = machine.trim() == "arm64";
    let metal_device = parse_metal_support(displays);
    Ok(Hardware {
        physical_ram,
        chip,
        gpu_cores,
        unified_memory,
        metal_device,
        working_set_limit: None,
        max_buffer_bytes: None,
        max_binding_bytes: None,
    })
}

#[cfg(target_os = "macos")]
fn command_output(program: &'static str, arguments: &[&str]) -> Result<String, HardwareError> {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .map_err(|_| HardwareError::CommandFailed(program))?;
    if !output.status.success() {
        return Err(HardwareError::CommandFailed(program));
    }
    String::from_utf8(output.stdout).map_err(|_| HardwareError::InvalidOutput)
}

/// Discover the current host inventory. Device limits that require the Metal
/// adapter remain explicit `None` until the safe adapter supplies them.
#[cfg(target_os = "macos")]
pub fn discover() -> Result<Hardware, HardwareError> {
    let memsize = command_output("/usr/sbin/sysctl", &["-n", "hw.memsize"])?;
    let brand = command_output("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"])?;
    let machine = command_output("/usr/sbin/sysctl", &["-n", "hw.machine"])?;
    let displays = command_output("/usr/sbin/system_profiler", &["SPDisplaysDataType"])
        .unwrap_or_else(|_| String::new());
    hardware_from_inventory(&memsize, &brand, &machine, &displays)
}

/// Hardware discovery is only supported on macOS.
#[cfg(not(target_os = "macos"))]
pub fn discover() -> Result<Hardware, HardwareError> {
    Err(HardwareError::UnsupportedPlatform)
}

#[cfg(test)]
mod tests {
    use super::{
        hardware_from_inventory, parse_chip, parse_gpu_cores, parse_memory_size,
        parse_metal_support,
    };
    use breeze_core::budget::{Bytes, Chip};

    #[test]
    fn parses_inventory_outputs_and_keeps_unknowns_explicit() {
        assert_eq!(parse_memory_size("34359738368\n"), Ok(Bytes::gib(32)));
        assert!(parse_memory_size("not-a-number").is_err());
        assert!(parse_memory_size("0").is_err());
        assert_eq!(parse_chip("Apple M2 Pro\n"), Chip::M2Pro);
        assert_eq!(parse_chip("Apple M3 Max"), Chip::M3Max);
        assert_eq!(parse_chip("Apple M4"), Chip::Other);
        let displays = "Graphics/Displays:\n  Apple M3 Max:\n    Total Number of Cores: 40\n    Metal Support: Metal 3\n";
        assert_eq!(parse_gpu_cores(displays), Some(40));
        assert!(parse_metal_support(displays));
        assert_eq!(parse_gpu_cores("Unknown display"), None);
        assert!(!parse_metal_support("Metal Support: No"));
        assert!(!parse_metal_support("Metal Support: Not Supported"));
        assert!(!parse_metal_support("Metal Support: None"));
        assert!(parse_metal_support(
            "Metal Support: Not Supported\nMetal Support: Metal 4"
        ));
        assert_eq!(
            parse_gpu_cores("Total Number of Cores: 0\nTotal Number of Cores: 40"),
            Some(40)
        );
        let hardware = hardware_from_inventory("51539607552", "Apple M3 Max", "arm64", displays)
            .expect("hardware inventory");
        assert_eq!(hardware.physical_ram, Bytes::gib(48));
        assert_eq!(hardware.chip, Chip::M3Max);
        assert_eq!(hardware.gpu_cores, Some(40));
        assert!(hardware.unified_memory);
        assert!(hardware.metal_device);
        assert!(hardware.working_set_limit.is_none());
        assert!(hardware.max_buffer_bytes.is_none());
        assert!(hardware.max_binding_bytes.is_none());
        let unknown = hardware_from_inventory(
            "34359738368",
            "Apple M2 Pro",
            "arm64",
            "Metal Support: Metal",
        )
        .expect("unknown core hardware");
        assert_eq!(unknown.gpu_cores, None);
    }
}
