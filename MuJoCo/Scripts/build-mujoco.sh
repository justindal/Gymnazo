#!/bin/bash
# Builds Frameworks/mujoco.xcframework for macOS, iOS and the iOS simulator (arm64) from
# MuJoCo's unmodified source. Needs Xcode, CMake and git; uses Ninja when it is installed.
#
# usage: Scripts/build-mujoco.sh [work-directory]
set -euo pipefail

VERSION=4.2.0
COMMIT=de0e1b204e988a2a014e24dcf17883f272fc119c
MACOS_TARGET=15.0
IOS_TARGET=18.0

package=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$package/.build/mujoco}
source=$work/source
output=$package/Frameworks/mujoco.xcframework

mkdir -p "$work"
if [[ ! -d $source/.git ]]; then
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$VERSION" \
        https://github.com/google-deepmind/mujoco.git "$source"
fi
if [[ $(git -C "$source" rev-parse HEAD) != "$COMMIT" ]]; then
    echo "error: $source is not MuJoCo $VERSION ($COMMIT)" >&2
    exit 1
fi

generator="Unix Makefiles"
if command -v ninja >/dev/null; then generator=Ninja; fi

# build <name> <sdk> <cmake system name> <deployment target>
build() {
    local name=$1 sdk=$2 system=$3 target=$4
    local build=$work/$name framework=$work/$name/framework/mujoco.framework

    echo "building $name"
    local -a platform=(-DCMAKE_OSX_SYSROOT="$sdk" -DCMAKE_OSX_DEPLOYMENT_TARGET="$target")
    if [[ $system != Darwin ]]; then platform+=(-DCMAKE_SYSTEM_NAME="$system"); fi
    # SUPPORTS_LLD=OFF keeps Xcode's linker when Homebrew's lld is installed, which cannot read
    # Apple clang's bitcode.
    if ! {
        cmake -S "$source" -B "$build" -G "$generator" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_OSX_ARCHITECTURES=arm64 \
            -DCMAKE_MODULE_PATH="$package/Scripts/cmake" \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
            -DSUPPORTS_LLD=OFF \
            -DCMAKE_MACOSX_BUNDLE=OFF \
            -DMUJOCO_BUILD_EXAMPLES=OFF \
            -DMUJOCO_BUILD_SIMULATE=OFF \
            -DMUJOCO_BUILD_TESTS=OFF \
            -DMUJOCO_TEST_PYTHON_UTIL=OFF \
            "${platform[@]}" &&
            cmake --build "$build" --target mujoco --parallel "$(sysctl -n hw.ncpu)"
    } >"$work/$name.log" 2>&1; then
        tail -40 "$work/$name.log" >&2
        echo "error: building $name failed, see $work/$name.log" >&2
        exit 1
    fi

    # macOS frameworks are versioned bundles, iOS ones are flat.
    rm -rf "$framework"
    local contents=$framework resources=$framework install_name=@rpath/mujoco.framework/mujoco
    if [[ $sdk == macosx ]]; then
        contents=$framework/Versions/A
        resources=$contents/Resources
        install_name=@rpath/mujoco.framework/Versions/A/mujoco
    fi
    mkdir -p "$contents/Headers" "$contents/Modules" "$resources"
    cp "$source"/include/mujoco/*.h "$contents/Headers/"
    cp "$source/dist/module.modulemap" "$contents/Modules/"
    cp -L "$build/lib/libmujoco.dylib" "$contents/mujoco"
    strip -x "$contents/mujoco" 2>/dev/null
    install_name_tool -id "$install_name" "$contents/mujoco" 2>/dev/null
    write_plist "$resources/Info.plist" "$sdk" "$target"
    if [[ $sdk == macosx ]]; then
        ln -s A "$framework/Versions/Current"
        local item
        for item in mujoco Headers Modules Resources; do
            ln -s "Versions/Current/$item" "$framework/$item"
        done
    fi
    codesign --force --sign - "$framework" 2>/dev/null
}

write_plist() {
    local plist=$1 sdk=$2 target=$3 platform minimum=MinimumOSVersion
    case $sdk in
    macosx) platform=MacOSX minimum=LSMinimumSystemVersion ;;
    iphoneos) platform=iPhoneOS ;;
    iphonesimulator) platform=iPhoneSimulator ;;
    esac
    rm -f "$plist"
    plutil -create xml1 "$plist"
    plutil -insert CFBundleIdentifier -string org.mujoco.framework "$plist"
    plutil -insert CFBundleName -string mujoco "$plist"
    plutil -insert CFBundleExecutable -string mujoco "$plist"
    plutil -insert CFBundlePackageType -string FMWK "$plist"
    plutil -insert CFBundleInfoDictionaryVersion -string 6.0 "$plist"
    plutil -insert CFBundleShortVersionString -string "$VERSION" "$plist"
    plutil -insert CFBundleVersion -string "$VERSION" "$plist"
    plutil -insert CFBundleSupportedPlatforms -array "$plist"
    plutil -insert CFBundleSupportedPlatforms.0 -string "$platform" "$plist"
    plutil -insert "$minimum" -string "$target" "$plist"
}

build macos macosx Darwin "$MACOS_TARGET"
build ios iphoneos iOS "$IOS_TARGET"
build ios-simulator iphonesimulator iOS "$IOS_TARGET"

rm -rf "$output"
mkdir -p "$(dirname "$output")"
xcodebuild -create-xcframework \
    -framework "$work/macos/framework/mujoco.framework" \
    -framework "$work/ios/framework/mujoco.framework" \
    -framework "$work/ios-simulator/framework/mujoco.framework" \
    -output "$output" >/dev/null

# MuJoCo's license and those of the libraries compiled into it travel with the binary.
{
    echo "MuJoCo $VERSION"
    echo
    cat "$source/LICENSE"
    for dependency in "$work"/macos/_deps/*-src; do
        name=$(basename "$dependency" -src)
        for license in "$dependency"/{LICENSE,COPYING,BSD-LICENSE,license}*; do
            [[ -f $license ]] || continue
            printf '\n\n%s\n\n' "$name ($(basename "$license"))"
            cat "$license"
        done
    done
} >"$output/LICENSES.txt"

echo "wrote $output"
