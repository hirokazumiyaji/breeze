//! CLI memory option parsing into pure admission overrides.

use std::fmt;

use breeze_core::budget::{Bytes, GIB, MIB, Options, Profile};

/// Explicit option parsing failures.
#[derive(Debug, PartialEq, Eq)]
pub enum OptionsError {
    InvalidSize,
    SizeOverflow,
    InvalidProfile,
    UnknownOption(String),
    MissingValue(&'static str),
    DuplicateOption(&'static str),
}

impl fmt::Display for OptionsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize => formatter.write_str("invalid binary memory size"),
            Self::SizeOverflow => formatter.write_str("memory size overflows bytes"),
            Self::InvalidProfile => formatter.write_str("unknown memory profile"),
            Self::UnknownOption(option) => write!(formatter, "unknown option: {option}"),
            Self::MissingValue(option) => write!(formatter, "missing value for {option}"),
            Self::DuplicateOption(option) => {
                write!(formatter, "duplicate option: {option}")
            }
        }
    }
}

impl std::error::Error for OptionsError {}

/// Parse a binary size such as `18G`, `32GiB`, `512M` or a bare byte count.
pub fn parse_size(text: &str) -> Result<Bytes, OptionsError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(OptionsError::InvalidSize);
    }
    let mut split = None;
    for (suffix, multiplier) in [
        ("GiB", GIB),
        ("MiB", MIB),
        ("KiB", 1024_u64),
        ("G", GIB),
        ("M", MIB),
        ("K", 1024_u64),
        ("B", 1_u64),
    ] {
        if let Some(number) = trimmed.strip_suffix(suffix) {
            split = Some((number, multiplier));
            break;
        }
    }
    let (number, multiplier) = split.unwrap_or((trimmed, 1));
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OptionsError::InvalidSize);
    }
    let count = number
        .parse::<u64>()
        .map_err(|_| OptionsError::SizeOverflow)?;
    let bytes = count
        .checked_mul(multiplier)
        .ok_or(OptionsError::SizeOverflow)?;
    Ok(Bytes::new(bytes))
}

/// Parse a supported profile name.
pub fn parse_profile(text: &str) -> Result<Profile, OptionsError> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("eco")
        || trimmed.eq_ignore_ascii_case("eco-stream")
        || trimmed.eq_ignore_ascii_case("EcoStream")
    {
        Ok(Profile::EcoStream)
    } else if trimmed.eq_ignore_ascii_case("balanced")
        || trimmed.eq_ignore_ascii_case("balanced-fast")
        || trimmed.eq_ignore_ascii_case("BalancedFast")
    {
        Ok(Profile::BalancedFast)
    } else {
        Err(OptionsError::InvalidProfile)
    }
}

/// Parse `--profile`, `--cap`/`--max-mem` and
/// `--measured-empty-process-peak` overrides.
pub fn parse_options(arguments: &[String]) -> Result<Options, OptionsError> {
    let mut profile = None;
    let mut cap = None;
    let mut measured = None;
    let mut index = 0_usize;
    while index < arguments.len() {
        let flag = &arguments[index];
        index += 1;
        match flag.as_str() {
            "--profile" => {
                if profile.is_some() {
                    return Err(OptionsError::DuplicateOption("profile"));
                }
                let Some(value) = arguments.get(index) else {
                    return Err(OptionsError::MissingValue("profile"));
                };
                index += 1;
                profile = Some(parse_profile(value)?);
            }
            "--cap" | "--max-mem" => {
                if cap.is_some() {
                    return Err(OptionsError::DuplicateOption("cap"));
                }
                let Some(value) = arguments.get(index) else {
                    return Err(OptionsError::MissingValue("cap"));
                };
                index += 1;
                cap = Some(parse_size(value)?);
            }
            "--measured-empty-process-peak" => {
                if measured.is_some() {
                    return Err(OptionsError::DuplicateOption("measured-empty-process-peak"));
                }
                let Some(value) = arguments.get(index) else {
                    return Err(OptionsError::MissingValue("measured-empty-process-peak"));
                };
                index += 1;
                measured = Some(parse_size(value)?);
            }
            other => return Err(OptionsError::UnknownOption(String::from(other))),
        }
    }
    Ok(Options {
        profile,
        cap,
        measured_empty_process_peak: measured,
    })
}

#[cfg(test)]
mod tests {
    use super::{OptionsError, parse_options, parse_profile, parse_size};
    use breeze_core::budget::{Bytes, Profile};

    #[test]
    fn parses_binary_sizes_profiles_and_overrides() {
        assert_eq!(parse_size("18G"), Ok(Bytes::gib(18)));
        assert_eq!(parse_size("32GiB"), Ok(Bytes::gib(32)));
        assert_eq!(parse_size("512M"), Ok(Bytes::mib(512)));
        assert_eq!(parse_size("1024K"), Ok(Bytes::new(1024 * 1024)));
        assert_eq!(parse_size("7B"), Ok(Bytes::new(7)));
        assert_eq!(parse_size("7"), Ok(Bytes::new(7)));
        assert_eq!(parse_size(""), Err(OptionsError::InvalidSize));
        assert_eq!(parse_size("1.5G"), Err(OptionsError::InvalidSize));
        assert_eq!(
            parse_size("18446744073709551615G"),
            Err(OptionsError::SizeOverflow)
        );
        assert_eq!(
            parse_size("18446744073709551616"),
            Err(OptionsError::SizeOverflow)
        );
        assert_eq!(parse_profile("eco"), Ok(Profile::EcoStream));
        assert_eq!(parse_profile("BalancedFast"), Ok(Profile::BalancedFast));
        assert_eq!(parse_profile("unknown"), Err(OptionsError::InvalidProfile));

        let arguments = vec![
            String::from("--profile"),
            String::from("balanced"),
            String::from("--cap"),
            String::from("28G"),
            String::from("--measured-empty-process-peak"),
            String::from("1G"),
        ];
        let options = parse_options(&arguments).expect("parsed options");
        assert_eq!(options.profile, Some(Profile::BalancedFast));
        assert_eq!(options.cap, Some(Bytes::gib(28)));
        assert_eq!(options.measured_empty_process_peak, Some(Bytes::gib(1)));
        let missing = vec![String::from("--cap")];
        assert_eq!(
            parse_options(&missing),
            Err(OptionsError::MissingValue("cap"))
        );
        let unknown = vec![String::from("--nope")];
        assert_eq!(
            parse_options(&unknown),
            Err(OptionsError::UnknownOption(String::from("--nope")))
        );
        let max_mem = vec![String::from("--max-mem"), String::from("18G")];
        assert_eq!(
            parse_options(&max_mem).expect("max-mem").cap,
            Some(Bytes::gib(18))
        );
        let duplicate = vec![
            String::from("--cap"),
            String::from("18G"),
            String::from("--max-mem"),
            String::from("20G"),
        ];
        assert_eq!(
            parse_options(&duplicate),
            Err(OptionsError::DuplicateOption("cap"))
        );
    }
}
