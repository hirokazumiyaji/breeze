#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
quint_version=0.35.0
apalache_version=0.62.4
apalache_sha256=8ac8488422c30d552735bae11b92a2d014d8e02e8608702acc08f9a2d8a9abb2
trace_count=64
trace_dir="$root/target/session-traces"

mode=full
if [ "$#" -gt 1 ]; then
  echo "usage: tools/check-spec.sh [--export-traces]" >&2
  exit 2
fi
case "${1:-}" in
  "")
    ;;
  --export-traces)
    mode=export
    ;;
  --help)
    echo "usage: tools/check-spec.sh [--export-traces]"
    exit 0
    ;;
  *)
    echo "check-spec: unknown argument: $1" >&2
    exit 2
    ;;
esac

tools_dir=$(mktemp -d)
cleanup() {
  rm -rf "$tools_dir"
}
trap cleanup EXIT

echo "check-spec: installing Quint $quint_version"
if ! npm install --prefix "$tools_dir" --ignore-scripts "@informalsystems/quint@$quint_version" >"$tools_dir/npm-install.log" 2>&1; then
  cat "$tools_dir/npm-install.log" >&2
  exit 1
fi
export PATH="$tools_dir/node_modules/.bin:$PATH"
export QUINT_HOME="$tools_dir"

cp "$root/docs/specs/session.qnt" "$tools_dir/session.qnt"
rm -rf "$trace_dir"
mkdir -p "$trace_dir"
echo "check-spec: exporting $trace_count session traces"
(
  cd "$tools_dir" || exit 1
  quint run session.qnt --backend=typescript --seed=17 --max-samples=64 --max-steps=30 \
    --n-traces="$trace_count" --invariant=safe \
    --out-itf="$trace_dir/session_{seq}.itf.json"
)
exported=$(find "$trace_dir" -maxdepth 1 -name 'session_*.itf.json' | wc -l | tr -d ' ')
if [ "$exported" -ne "$trace_count" ]; then
  echo "check-spec: expected $trace_count traces but found $exported" >&2
  exit 1
fi
if [ "$mode" = "export" ]; then
  echo "check-spec: exported $exported traces to $trace_dir"
  exit 0
fi

if [ ! -f "$tools_dir/apalache.tgz" ]; then
  echo "check-spec: downloading Apalache $apalache_version"
  downloaded=0
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    if gh release download "v$apalache_version" --repo apalache-mc/apalache \
      --pattern apalache.tgz --dir "$tools_dir"; then
      downloaded=1
    fi
  fi
  if [ "$downloaded" -ne 1 ]; then
    curl -fsSL \
      "https://github.com/apalache-mc/apalache/releases/download/v$apalache_version/apalache.tgz" \
      -o "$tools_dir/apalache.tgz"
  fi
fi
echo "$apalache_sha256  $tools_dir/apalache.tgz" | shasum -a 256 -c -
mkdir -p "$tools_dir/apalache-dist-$apalache_version"
tar -xzf "$tools_dir/apalache.tgz" -C "$tools_dir/apalache-dist-$apalache_version"

echo "check-spec: running Quint typecheck, examples, simulation and TLC"
(
  cd "$tools_dir" || exit 1
  quint typecheck session.qnt
  quint test session.qnt --backend=typescript
  quint run session.qnt --backend=typescript --seed=17 --max-samples=1000 --max-steps=30 \
    --invariant=safe --verbosity=1
  quint verify session.qnt --backend=tlc --invariant=safe --verbosity=3
)

echo "check-spec: replaying exported traces through Rust"
BREEZE_SESSION_TRACES="$trace_dir" BREEZE_REQUIRE_SESSION_TRACES=1 \
  cargo test --manifest-path "$root/Cargo.toml" -p breeze-core --test session --locked
