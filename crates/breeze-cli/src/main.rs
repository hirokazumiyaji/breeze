#![forbid(unsafe_code)]

use std::process::ExitCode;

use breeze_core as _;
use breeze_metal as _;
use breeze_models as _;

const USAGE: &str = "\
breeze - local inference engine for Apple Silicon

Usage: breeze [--help] [--version]
       breeze run MODEL [OPTIONS]
       breeze bench MODEL [OPTIONS]
       breeze serve MODEL [OPTIONS] (requires --features serve)

Options:
  -h, --help     Show this help and exit
  -V, --version  Show the package version and exit
";

fn main() -> ExitCode {
    let all_arguments: Vec<String> = std::env::args().skip(1).collect();
    if all_arguments.first().map(String::as_str) == Some("run") {
        return breeze_cli::run::run_cli(&all_arguments[1..]);
    }
    if all_arguments.first().map(String::as_str) == Some("bench") {
        return breeze_cli::bench::run_cli(&all_arguments[1..]);
    }
    if all_arguments.first().map(String::as_str) == Some("serve") {
        #[cfg(feature = "serve")]
        {
            return ExitCode::from(
                u8::try_from(breeze_cli::serve::run_cli(&all_arguments[1..])).unwrap_or(1),
            );
        }
        #[cfg(not(feature = "serve"))]
        {
            eprintln!("serve is unavailable in this build");
            return ExitCode::from(2);
        }
    }
    let mut arguments = all_arguments.into_iter();
    let first = arguments.next();
    let has_extra = arguments.next().is_some();
    match first.as_deref() {
        Some("--help" | "-h") if !has_extra => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("--version" | "-V") if !has_extra => {
            println!("breeze {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some(flag @ ("--help" | "-h" | "--version" | "-V")) if has_extra => {
            eprintln!("breeze: unexpected argument after '{flag}'");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
        Some(command) => {
            eprintln!("breeze: unknown command '{command}'");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
        None => {
            eprintln!("breeze: missing command");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
