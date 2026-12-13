#!/bin/bash
# Add a Finder-launchable app while retaining the documented command-line entry.
set -euo pipefail
stage="${1:?release staging directory required}"
version="${2:?version required}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 2
[[ "$(uname -s)" == Darwin && -x "$stage/particle-hive-rs" ]] || exit 2
app="$stage/Particle-Dance.app"
[[ ! -e "$app" ]] || exit 2
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$tmp/Studio.iconset"
resources="$app/Contents/Resources"
for size in 16 32 128 256 512; do
  for scale in 1 2; do
    suffix=""
    if [[ "$scale" == 2 ]]; then suffix="@2x"; fi
    pixels=$((size*scale))
    sips -z "$pixels" "$pixels" crates/hive-app/assets/icon.png \
      --out "$tmp/Studio.iconset/icon_${size}x${size}${suffix}.png" >/dev/null
  done
done
iconutil -c icns "$tmp/Studio.iconset" -o "$resources/Studio.icns"
cp LICENSE THIRD_PARTY_NOTICES.md "$resources/"
cp -R docs/licenses "$resources/"
cp crates/hive-app/assets/fonts/OFL.txt "$resources/licenses/LXGW-WenKai-OFL.txt"
cp "$stage/particle-hive-rs" "$app/Contents/MacOS/particle-dance"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>particle-dance</string>
    <key>CFBundleName</key><string>Particle/Dance</string>
    <key>CFBundleDisplayName</key><string>Particle/Dance</string>
    <key>CFBundleIconFile</key><string>Studio.icns</string>
    <key>CFBundleIdentifier</key><string>io.github.felixjiashengfu.particle-hive-rs</string>
    <key>CFBundleVersion</key><string>$version</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
# Ad hoc only. The package is neither Developer ID signed nor notarized.
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=2 "$app"
