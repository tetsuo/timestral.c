#!/usr/bin/env bash
set -euo pipefail

version=$1
target=$2
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Expected major.minor.patch' >&2; exit 1; }
case "$(uname -sm):$target" in
  "Linux x86_64:linux-x86_64-cpu"|"Linux aarch64:linux-arm64-cpu") ;;
  "Darwin arm64:macos-arm64-cpu") export MACOSX_DEPLOYMENT_TARGET=14.0 COPYFILE_DISABLE=1 ;;
  *) echo "Unsupported host or target: $target" >&2; exit 1 ;;
esac

src=$(cd "$(dirname "$0")/.." && pwd)
name="timestral-$version-$target"
mkdir -p "$src/build" "$src/dist"
work=$(mktemp -d "$src/build/package.XXXXXX")
trap 'rm -rf "$work"' EXIT
prefix="$work/$name"
cmake -S "$src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DTIMESTRAL_VERSION="$version" -DTIMESTRAL_BUILD_CLI=ON -DBUILD_TESTING=ON
cmake --build "$work/build" --parallel
ctest --test-dir "$work/build" --output-on-failure
cmake --install "$work/build"

nn="$work/build/_deps/nn_cpu-src"
cmp "$nn/lib/libnn.a" "$prefix/lib/timestral/libnn.a"

# Also check source embedding using the already verified dependencies.
cmake -S "$src/tests/consumer" -B "$work/embedded" -DTIMESTRAL_SOURCE="$src" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_NN_CPU="$nn" \
  -DFETCHCONTENT_SOURCE_DIR_YYJSON="$work/build/_deps/yyjson-src"
cmake --build "$work/embedded" --parallel
"$work/embedded/consumer"

{
  echo "$name"
  git -C "$src" rev-parse HEAD
  cc --version | awk 'NR == 1'
  cmake --version | awk 'NR == 1'
  head -n 2 "$nn/build.txt"
  if [[ $target == linux-* ]]; then
    dpkg-query -W libopenblas-dev
  else
    echo "macOS $MACOSX_DEPLOYMENT_TARGET+"
  fi
} > "$prefix/build.txt"

# Exercise the exact archive from a new prefix with no original build tree.
tar -czf "$work/$name.tar.gz" -C "$work" "$name"
rm -rf "$prefix" "$work/build" "$work/embedded"
mkdir "$work/unpacked"
cd "$work/unpacked"
tar -xzf "$work/$name.tar.gz"
prefix="$PWD/$name"
"$prefix/bin/timestral" --help
if [[ $target == linux-* ]]; then
  readelf -d "$prefix/lib/libtimestral.so" | grep -F "[libtimestral.so.${version%%.*}]"
else
  otool -D "$prefix/lib/libtimestral.dylib" | grep -Fx "@rpath/libtimestral.${version%%.*}.dylib"
fi

for shared in OFF ON; do
  build="$work/consumer-$shared"
  cmake -S "$src/tests/consumer" -B "$build" -DCMAKE_PREFIX_PATH="$prefix" \
    -DEXPECTED_VERSION="$version" -DBUILD_SHARED_LIBS="$shared"
  cmake --build "$build"
  "$build/consumer"
done

crate="$work/crate"
mkdir "$crate"
cp -R "$src/bindings/rust"/{build.rs,src,examples} "$src/LICENSE" "$crate/"
sed "/^\[package\]$/,/^\[/s/^version = .*/version = \"$version\"/" \
  "$src/bindings/rust/Cargo.toml" > "$crate/Cargo.toml"

export TIMESTRAL_LIB_DIR="$prefix/lib" CARGO_TARGET_DIR="$work/rust"
crate_archive="$CARGO_TARGET_DIR/package/timestral-$version.crate"
cargo package --manifest-path "$crate/Cargo.toml"
tar -xzf "$crate_archive"
cargo test --release --manifest-path "timestral-$version/Cargo.toml"

export PKG_CONFIG_LIBDIR="./$name/lib/pkgconfig" PKG_CONFIG_PATH=
for module in timestral timestral-static; do
  pkg-config --exact-version="$version" "$module"
  read -r -a flags <<< "$(pkg-config --cflags --libs "$module")"
  cc "$src/tests/consumer/main.c" "${flags[@]}" -Wl,-rpath,"$prefix/lib" -o "$work/$module"
  "$work/$module"
done
mv "$work/$name.tar.gz" "$crate_archive" "$src/dist/"
