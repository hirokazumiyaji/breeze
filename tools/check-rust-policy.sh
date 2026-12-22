#!/usr/bin/env bash
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$script_dir/.." && pwd)

if ! command -v python3 >/dev/null 2>&1; then
  echo "check-rust-policy: python3 is required" >&2
  exit 2
fi

exec python3 - "$root" "$@" <<'PY'
import json
import os
import re
import subprocess
import sys

ROOT = sys.argv[1]
ARGS = sys.argv[2:]

FORBIDDEN_IDENTIFIERS = ("unsafe", "Clone", "clone", "clone_from", "cloned")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RAW_STRING = re.compile(r'(?:br|cr|r)(#*)"')
CRATE_ROOTS = {
    "breeze-core": ["crates/breeze-core/src/lib.rs"],
    "breeze-models": ["crates/breeze-models/src/lib.rs"],
    "breeze-metal": ["crates/breeze-metal/src/lib.rs"],
    "breeze-cli": [
        "crates/breeze-cli/src/main.rs",
        "crates/breeze-cli/src/lib.rs",
    ],
}
UNSAFE_ALLOWANCES = {os.path.join("crates", "breeze-msl", "src", "lib.rs"): 1}
PORTABLE_CRATES = ("breeze-core", "breeze-models")
ALLOWED_PORTABLE_DEPENDENCIES = {
    "breeze-core": set(),
    "breeze-models": {"breeze-core"},
}
SKIPPED_RELATIVE_DIRECTORIES = {"target", ".git", "node_modules", "tools/policy-fixtures"}


def blank_out(characters, start, end):
    for position in range(start, end):
        if characters[position] != "\n":
            characters[position] = " "


def mask_non_code(text):
    characters = list(text)
    length = len(text)
    index = 0
    while index < length:
        character = text[index]
        if character == "/" and index + 1 < length and text[index + 1] == "/":
            end = text.find("\n", index)
            if end == -1:
                end = length
            blank_out(characters, index, end)
            index = end
            continue
        if character == "/" and index + 1 < length and text[index + 1] == "*":
            depth = 1
            end = index + 2
            while end < length and depth > 0:
                if text.startswith("/*", end):
                    depth += 1
                    end += 2
                elif text.startswith("*/", end):
                    depth -= 1
                    end += 2
                else:
                    end += 1
            blank_out(characters, index, end)
            index = end
            continue
        previous_is_identifier = index > 0 and (
            text[index - 1].isalnum() or text[index - 1] == "_"
        )
        if not previous_is_identifier:
            raw = RAW_STRING.match(text, index)
            if raw:
                closing = '"' + raw.group(1)
                end = text.find(closing, raw.end())
                end = length if end == -1 else end + len(closing)
                blank_out(characters, index, end)
                index = end
                continue
        if character == '"':
            end = index + 1
            while end < length:
                if text[end] == "\\":
                    end += 2
                elif text[end] == '"':
                    end += 1
                    break
                else:
                    end += 1
            if end > length:
                end = length
            blank_out(characters, index, end)
            index = end
            continue
        if character == "'":
            if index + 1 < length and text[index + 1] == "\\":
                cursor = index + 2
                if cursor + 1 < length and text[cursor] == "u" and text[cursor + 1] == "{":
                    closing = text.find("}", cursor + 2)
                    if closing != -1 and closing + 1 < length and text[closing + 1] == "'":
                        end = closing + 2
                        blank_out(characters, index, end)
                        index = end
                        continue
                elif (
                    cursor + 3 < length
                    and text[cursor] == "x"
                    and text[cursor + 3] == "'"
                ):
                    end = cursor + 4
                    blank_out(characters, index, end)
                    index = end
                    continue
                elif cursor + 1 < length and text[cursor + 1] == "'":
                    end = cursor + 2
                    blank_out(characters, index, end)
                    index = end
                    continue
            if (
                index + 2 < length
                and text[index + 1] != "'"
                and text[index + 2] == "'"
            ):
                blank_out(characters, index, index + 3)
                index += 3
                continue
        index += 1
    return "".join(characters)


def relative(path):
    return os.path.relpath(path, ROOT)


def crate_for_path(path):
    parts = relative(path).split(os.sep)
    if len(parts) >= 3 and parts[0] == "crates":
        return parts[1]
    return None


def is_in_crate_source(path, crate):
    parts = relative(path).split(os.sep)
    return len(parts) >= 4 and parts[0] == "crates" and parts[1] == crate and parts[2] == "src"


def scan_rust_file(path, crate=None, in_source=False, unsafe_allowance=None):
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as error:
        return [f"{relative(path)}: cannot read Rust source: {error}"]
    masked = mask_non_code(text)
    forbidden = set(FORBIDDEN_IDENTIFIERS)
    if crate is None:
        crate = crate_for_path(path)
    if crate in PORTABLE_CRATES and (in_source or is_in_crate_source(path, crate)):
        forbidden.add("std")
        if crate == "breeze-core":
            forbidden.add("alloc")
    if unsafe_allowance is None:
        unsafe_allowance = UNSAFE_ALLOWANCES.get(relative(path), 0)
    errors = []
    for match in IDENTIFIER.finditer(masked):
        identifier = match.group(0)
        if identifier not in forbidden:
            continue
        if identifier == "unsafe" and unsafe_allowance > 0:
            unsafe_allowance -= 1
            continue
        line = text.count("\n", 0, match.start()) + 1
        last_newline = text.rfind("\n", 0, match.start())
        column = match.start() - last_newline
        reason = "forbidden identifier"
        if identifier == "alloc":
            reason = "allocator use is forbidden in breeze-core"
        errors.append(
            f"{relative(path)}:{line}:{column}: {reason} '{identifier}' (Rust policy)"
        )
    return errors


def find_rust_files(base):
    files = []
    for directory, directories, filenames in os.walk(base):
        directories[:] = sorted(
            name
            for name in directories
            if os.path.relpath(os.path.join(directory, name), ROOT)
            not in SKIPPED_RELATIVE_DIRECTORIES
        )
        for filename in sorted(filenames):
            if filename.endswith(".rs"):
                files.append(os.path.join(directory, filename))
    return files


def check_crate_roots():
    errors = []
    for crate, paths in CRATE_ROOTS.items():
        for path in paths:
            full_path = os.path.join(ROOT, path)
            try:
                with open(full_path, encoding="utf-8") as handle:
                    text = handle.read()
            except OSError as error:
                errors.append(f"{path}: cannot read crate root: {error}")
                continue
            masked = mask_non_code(text)
            if "#![forbid(unsafe_code)]" not in masked:
                errors.append(f"{path}: missing #![forbid(unsafe_code)]")
            if crate in PORTABLE_CRATES:
                if "#![no_std]" not in masked:
                    errors.append(f"{path}: portable crate must declare #![no_std]")
                if re.search(r"\bextern\s+crate\s+std\b", masked):
                    errors.append(f"{path}: portable crate must not link std")
    return errors


def check_metadata(manifest, locked):
    environment = os.environ.copy()
    environment["CARGO_NET_OFFLINE"] = "true"
    command = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--manifest-path",
        manifest,
    ]
    if locked:
        command.append("--locked")
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        return [f"cargo metadata failed for {relative(manifest)}: {detail}"]
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        return [f"cargo metadata returned invalid JSON: {error}"]
    packages = {package["name"]: package for package in metadata.get("packages", [])}
    errors = []
    for crate in PORTABLE_CRATES:
        package = packages.get(crate)
        if package is None:
            errors.append(f"missing portable package '{crate}' in cargo metadata")
            continue
        for dependency in package.get("dependencies", []):
            kind = dependency.get("kind")
            if kind not in (None, "build"):
                continue
            name = dependency.get("name")
            optional = dependency.get("optional", False)
            if name not in ALLOWED_PORTABLE_DEPENDENCIES[crate]:
                qualifiers = []
                if optional:
                    qualifiers.append("optional")
                if kind == "build":
                    qualifiers.append("build")
                qualifier = " ".join(qualifiers)
                if qualifier:
                    qualifier += " "
                errors.append(
                    f"{crate} may not depend on '{name}' ({qualifier}dependency)"
                )
            elif optional:
                errors.append(
                    f"{crate} dependency '{name}' must not be optional"
                )
            elif dependency.get("source") is not None:
                errors.append(
                    f"{crate} dependency '{name}' must be a workspace path dependency"
                )
            elif kind == "build":
                errors.append(
                    f"{crate} may not have a build dependency on '{name}'"
                )
            elif name not in packages:
                errors.append(
                    f"{crate} dependency '{name}' must resolve to a workspace member"
                )
            else:
                dependency_path = dependency.get("path")
                member_directory = os.path.dirname(
                    packages[name].get("manifest_path", "")
                )
                if (
                    not dependency_path
                    or os.path.realpath(dependency_path)
                    != os.path.realpath(member_directory)
                ):
                    errors.append(
                        f"{crate} dependency '{name}' must resolve to the workspace member at '{relative(member_directory)}'"
                    )
    return errors


def self_test():
    failures = []
    rust_directory = os.path.join(ROOT, "tools", "policy-fixtures", "rust")
    invalid_fixtures = {
        "invalid/unsafe_decl.rs": "forbidden identifier 'unsafe'",
        "invalid/clone_derive.rs": "forbidden identifier 'Clone'",
        "invalid/clone_trait_call.rs": "forbidden identifier 'Clone'",
        "invalid/clone_alias.rs": "forbidden identifier 'Clone'",
        "invalid/clone_impl.rs": "forbidden identifier 'Clone'",
        "invalid/clone_method_call.rs": "forbidden identifier 'clone'",
        "invalid/cloned_adapter.rs": "forbidden identifier 'cloned'",
        "invalid/clone_from_call.rs": "forbidden identifier 'clone_from'",
        "invalid/arc_clone.rs": "forbidden identifier 'clone'",
        "invalid/char_escape_unsafe.rs": "forbidden identifier 'unsafe'",
    }
    for fixture, expected in invalid_fixtures.items():
        path = os.path.join(rust_directory, fixture)
        errors = scan_rust_file(path)
        if not errors:
            failures.append(f"fixture {fixture} was accepted but must be rejected")
            continue
        if not any(expected in error for error in errors):
            failures.append(
                f"fixture {fixture} lacked diagnostic {expected!r}: {errors}"
            )
            continue
        print(f"rejected {fixture}: {errors[0]}")
    valid_path = os.path.join(rust_directory, "valid", "move_only.rs")
    valid_errors = scan_rust_file(valid_path)
    if valid_errors:
        failures.append(f"valid fixture move_only.rs was rejected: {valid_errors}")
    else:
        print("accepted valid/move_only.rs")
    models_alloc_path = os.path.join(rust_directory, "valid", "models_alloc.rs")
    models_alloc_errors = scan_rust_file(
        models_alloc_path, crate="breeze-models", in_source=True
    )
    if models_alloc_errors:
        failures.append(
            f"valid fixture models_alloc.rs was rejected: {models_alloc_errors}"
        )
    else:
        print("accepted valid/models_alloc.rs")
    core_alloc_path = os.path.join(rust_directory, "invalid", "core_alloc.rs")
    core_alloc_errors = scan_rust_file(
        core_alloc_path, crate="breeze-core", in_source=True
    )
    expected_core_alloc = "allocator use is forbidden in breeze-core"
    if not any(expected_core_alloc in error for error in core_alloc_errors):
        failures.append(
            f"allocator fixture lacked diagnostic {expected_core_alloc!r}: {core_alloc_errors}"
        )
    else:
        print(f"rejected core_alloc: {core_alloc_errors[0]}")
    second_unsafe_path = os.path.join(rust_directory, "invalid", "second_unsafe.rs")
    second_unsafe_errors = scan_rust_file(second_unsafe_path, unsafe_allowance=1)
    if len(second_unsafe_errors) != 1:
        failures.append(
            f"second unsafe block must be the only error: {second_unsafe_errors}"
        )
    else:
        print(f"rejected second_unsafe: {second_unsafe_errors[0]}")
    manifest = os.path.join(
        ROOT, "tools", "policy-fixtures", "cargo", "forbidden-dependency", "Cargo.toml"
    )
    dependency_errors = check_metadata(manifest, locked=False)
    expected = "breeze-core may not depend on 'serde'"
    if not any(expected in error for error in dependency_errors):
        failures.append(
            f"dependency fixture lacked diagnostic {expected!r}: {dependency_errors}"
        )
    else:
        print(f"rejected forbidden-dependency: {dependency_errors[0]}")
    external_path_manifest = os.path.join(
        ROOT,
        "tools",
        "policy-fixtures",
        "cargo",
        "external-path-dependency",
        "Cargo.toml",
    )
    external_path_errors = check_metadata(external_path_manifest, locked=False)
    expected_external_path = (
        "breeze-models dependency 'breeze-core' must resolve to the workspace member at"
    )
    if not any(expected_external_path in error for error in external_path_errors):
        failures.append(
            f"external path fixture lacked diagnostic {expected_external_path!r}: {external_path_errors}"
        )
    else:
        print(f"rejected external-path-dependency: {external_path_errors[0]}")
    if failures:
        for failure in failures:
            print(f"check-rust-policy: {failure}", file=sys.stderr)
        return 1
    print("check-rust-policy: self-test passed")
    return 0


def main():
    if ARGS == ["--self-test"]:
        return self_test()
    if ARGS:
        print("usage: tools/check-rust-policy.sh [--self-test]", file=sys.stderr)
        return 2
    failures = []
    failures.extend(check_metadata(os.path.join(ROOT, "Cargo.toml"), locked=True))
    failures.extend(check_crate_roots())
    rust_files = find_rust_files(ROOT)
    for path in rust_files:
        failures.extend(scan_rust_file(path))
    if failures:
        for failure in failures:
            print(f"check-rust-policy: {failure}", file=sys.stderr)
        return 1
    print(
        f"check-rust-policy: checked {len(rust_files)} Rust files and 5 workspace packages"
    )
    return 0


sys.exit(main())
PY
