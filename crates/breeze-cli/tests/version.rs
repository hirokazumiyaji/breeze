use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, Output};

enum Json {
    Null,
    Bool,
    Number,
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            index: 0,
        }
    }

    fn parse(mut self) -> Result<Json, String> {
        self.skip_whitespace();
        let value = self.parse_value()?;
        self.skip_whitespace();
        if self.index != self.bytes.len() {
            return Err(format!("trailing JSON at byte {}", self.index));
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(Json::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(Json::Bool)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(Json::Bool)
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(format!("unexpected byte {other} at {}", self.index)),
            None => Err(String::from("unexpected end of JSON")),
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(Json::Object(map)),
                _ => return Err(String::from("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(Json::Array(items)),
                _ => return Err(String::from("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut bytes = Vec::new();
        loop {
            let Some(byte) = self.next() else {
                return Err(String::from("unterminated string"));
            };
            match byte {
                b'"' => {
                    return String::from_utf8(bytes)
                        .map_err(|_| String::from("string is not valid UTF-8"));
                }
                b'\\' => {
                    let Some(escaped) = self.next() else {
                        return Err(String::from("unterminated escape"));
                    };
                    match escaped {
                        b'"' => bytes.push(b'"'),
                        b'\\' => bytes.push(b'\\'),
                        b'/' => bytes.push(b'/'),
                        b'b' => bytes.push(0x08),
                        b'f' => bytes.push(0x0c),
                        b'n' => bytes.push(b'\n'),
                        b'r' => bytes.push(b'\r'),
                        b't' => bytes.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let Some(character) = char::from_u32(code) else {
                                return Err(String::from("invalid unicode escape"));
                            };
                            let mut encoded = [0_u8; 4];
                            bytes.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
                        }
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                other if other < 0x20 => {
                    return Err(String::from("control character in string"));
                }
                other => bytes.push(other),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0_u32;
        for _ in 0..4 {
            let Some(byte) = self.next() else {
                return Err(String::from("truncated unicode escape"));
            };
            let digit = match byte {
                b'0'..=b'9' => u32::from(byte - b'0'),
                b'a'..=b'f' => u32::from(byte - b'a') + 10,
                b'A'..=b'F' => u32::from(byte - b'A') + 10,
                _ => return Err(String::from("invalid hex digit")),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() || matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.index += 1;
            } else {
                break;
            }
        }
        Ok(Json::Number)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.index += 1;
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        let end = self.index + literal.len();
        if self.bytes.get(self.index..end) == Some(literal) {
            self.index = end;
            Ok(())
        } else {
            Err(format!("expected literal at byte {}", self.index))
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        match self.next() {
            Some(byte) if byte == expected => Ok(()),
            _ => Err(format!(
                "expected '{}' at byte {}",
                expected as char, self.index
            )),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.index += 1;
        Some(byte)
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_breeze"))
        .args(args)
        .output()
        .expect("breeze process starts")
}

fn stdout_of(output: &Output) -> &str {
    std::str::from_utf8(&output.stdout).expect("stdout is UTF-8")
}

#[test]
fn version_reports_the_package_version() {
    let output = run(&["--version"]);
    assert!(output.status.success(), "breeze --version failed");
    let stdout = stdout_of(&output);
    assert!(
        stdout.starts_with("breeze "),
        "version must begin with 'breeze ': {stdout:?}"
    );
    assert_eq!(
        stdout.trim_end(),
        format!("breeze {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn help_explains_usage_and_exits_successfully() {
    let output = run(&["--help"]);
    assert!(output.status.success(), "breeze --help failed");
    let stdout = stdout_of(&output);
    assert!(
        stdout.contains("Usage: breeze"),
        "help shows usage: {stdout:?}"
    );
    assert!(
        stdout.contains("--version"),
        "help lists --version: {stdout:?}"
    );
}

#[test]
fn unknown_command_returns_exit_code_two() {
    let output = run(&["frobnicate"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("stderr is UTF-8");
    assert!(
        stderr.contains("unknown command"),
        "unknown command diagnostic: {stderr:?}"
    );
}

#[test]
fn missing_command_returns_exit_code_two() {
    let output = run(&[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(!output.stderr.is_empty(), "missing command explains itself");
}

#[test]
fn extra_argument_after_known_flag_is_rejected() {
    let output = run(&["--version", "extra"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = std::str::from_utf8(&output.stderr).expect("stderr is UTF-8");
    assert!(
        stderr.contains("unexpected argument after '--version'"),
        "extra argument diagnostic: {stderr:?}"
    );
}

#[test]
fn workspace_package_edges_follow_ownership() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("Cargo.toml");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));
    let output = Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--locked",
            "--manifest-path",
        ])
        .arg(&manifest)
        .output()
        .expect("cargo metadata runs");
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("metadata is UTF-8");
    let json = Parser::new(&text).parse().expect("metadata JSON parses");
    let Json::Object(mut root) = json else {
        panic!("metadata root is not an object");
    };
    let Some(Json::Array(packages)) = root.remove("packages") else {
        panic!("metadata packages are missing");
    };
    let mut edges = BTreeMap::new();
    for package in packages {
        let Json::Object(mut fields) = package else {
            panic!("package is not an object");
        };
        let Some(Json::String(name)) = fields.remove("name") else {
            panic!("package name is missing");
        };
        let dependencies = match fields.remove("dependencies") {
            Some(Json::Array(items)) => items,
            Some(Json::Null) | None => Vec::new(),
            Some(_) => panic!("dependencies is not an array"),
        };
        let mut normal = Vec::new();
        for dependency in dependencies {
            let Json::Object(mut dep_fields) = dependency else {
                panic!("dependency is not an object");
            };
            let Some(Json::String(dep_name)) = dep_fields.remove("name") else {
                panic!("dependency name is missing");
            };
            let kind = match dep_fields.remove("kind") {
                Some(Json::Null) | None => None,
                Some(Json::String(kind)) => Some(kind),
                Some(_) => panic!("dependency kind is invalid"),
            };
            if kind.is_none() || kind.as_deref() == Some("build") {
                normal.push(dep_name);
            }
        }
        normal.sort();
        edges.insert(name, normal);
    }
    assert_eq!(edges.len(), 5, "five workspace members are present");
    assert!(
        edges
            .get("breeze-core")
            .expect("breeze-core package is present")
            .is_empty(),
        "breeze-core has no normal or build dependencies"
    );
    assert_eq!(
        edges
            .get("breeze-models")
            .expect("breeze-models package is present")
            .join(","),
        "breeze-core"
    );
    assert_eq!(
        edges
            .get("breeze-metal")
            .expect("breeze-metal package is present")
            .join(","),
        "breeze-core,wgpu"
    );
    assert_eq!(
        edges
            .get("breeze-cli")
            .expect("breeze-cli package is present")
            .join(","),
        "breeze-core,breeze-metal,breeze-models,breeze-msl,tiktoken,tokenizers,wgpu,zune-jpeg,zune-png"
    );
    assert_eq!(
        edges
            .get("breeze-msl")
            .expect("breeze-msl package is present")
            .join(","),
        "wgpu"
    );
}
