#!/usr/bin/env bash
# Downloads the SDL2 source release and drops it into the Android project (native sources + SDL's Java glue).
set -euo pipefail
SDL_VER="${SDL_VER:-2.30.9}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
curl -fsSL "https://github.com/libsdl-org/SDL/releases/download/release-${SDL_VER}/SDL2-${SDL_VER}.tar.gz" -o "$TMP/sdl.tgz"
tar -xzf "$TMP/sdl.tgz" -C "$TMP"
SRC="$TMP/SDL2-${SDL_VER}"
rm -rf "$ROOT/app/jni/SDL" "$ROOT/app/src/main/java/org"
mkdir -p "$ROOT/app/jni/SDL" "$ROOT/app/src/main/java/org/libsdl"
cp -r "$SRC/include" "$SRC/src" "$SRC/Android.mk" "$ROOT/app/jni/SDL/"
cp -r "$SRC/android-project/app/src/main/java/org/libsdl/app" "$ROOT/app/src/main/java/org/libsdl/"
echo "SDL ${SDL_VER} ready"
