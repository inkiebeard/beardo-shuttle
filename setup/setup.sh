#!/bin/sh
# Sets up beardo-shuttle on macOS or Linux: Ollama, the shuttle program with
# its window, Piper with the voices in voices.txt, and the models in
# models.txt. (On Windows, use setup.ps1.)
#
# Every download is kept in the cache folder (setup/cache beside this
# script) and taken from there next time, so a copy of this folder that has
# been run once can set up another machine with no network (--offline).
# Running it again is safe: it skips whatever is already in place and
# resumes interrupted downloads.
#
#   sh setup/setup.sh [options]
#
#   --offline         use only what is in the cache; never touch the network
#   --all-platforms   also cache Piper and Ollama for the other OSes
#   --models "a b"    set up these models instead of those in models.txt
#   --skip-build | --skip-voices | --skip-models (the last leaves Ollama alone too)
#   --no-export       don't copy models into the cache (they are the bulk of it)
#   --cache DIR       keep downloads in DIR instead of setup/cache

set -u

OFFLINE=0 ALL=0 SKIP_BUILD=0 SKIP_VOICES=0 SKIP_MODELS=0 NO_EXPORT=0 MODELS="" CACHE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --offline) OFFLINE=1 ;;
        --all-platforms) ALL=1 ;;
        --skip-build) SKIP_BUILD=1 ;;
        --skip-voices) SKIP_VOICES=1 ;;
        --skip-models) SKIP_MODELS=1 ;;
        --no-export) NO_EXPORT=1 ;;
        --models) MODELS=$2; shift ;;
        --cache) CACHE=$2; shift ;;
        -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
CACHE=${CACHE:-$HERE/cache}
mkdir -p "$CACHE" && CACHE=$(cd "$CACHE" && pwd)

PIPER_RELEASE=https://github.com/rhasspy/piper/releases/download/2023.11.14-2
PIPER_ASSETS="piper_windows_amd64.zip piper_macos_aarch64.tar.gz piper_macos_x64.tar.gz piper_linux_x86_64.tar.gz piper_linux_aarch64.tar.gz piper_linux_armv7l.tar.gz"
OLLAMA_ASSETS="OllamaSetup.exe Ollama-darwin.zip ollama-linux-amd64.tar.zst ollama-linux-arm64.tar.zst"
VOICES=https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0
# The server the ollama command talks to: OLLAMA_HOST, as it reads it.
OLLAMA_URL=$(echo "${OLLAMA_HOST:-127.0.0.1:11434}" | sed 's/0\.0\.0\.0/127.0.0.1/')
case "$OLLAMA_URL" in http://*|https://*) ;; *) OLLAMA_URL="http://$OLLAMA_URL" ;; esac

ARCH=$(uname -m)
OLLAMA_ASSET=""
case "$(uname -s)" in
    Darwin)
        OS=macos
        DATA="$HOME/Library/Application Support/beardo-shuttle"
        CONFIG="$DATA/config.toml"
        case "$ARCH" in arm64) PIPER_ASSET=piper_macos_aarch64.tar.gz ;; *) PIPER_ASSET=piper_macos_x64.tar.gz ;; esac
        ;;
    Linux)
        OS=linux
        DATA="${XDG_DATA_HOME:-$HOME/.local/share}/beardo-shuttle"
        CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/beardo-shuttle/config.toml"
        case "$ARCH" in
            x86_64|amd64) PIPER_ASSET=piper_linux_x86_64.tar.gz OLLAMA_ASSET=ollama-linux-amd64.tar.zst ;;
            aarch64|arm64) PIPER_ASSET=piper_linux_aarch64.tar.gz OLLAMA_ASSET=ollama-linux-arm64.tar.zst ;;
            armv7l) PIPER_ASSET=piper_linux_armv7l.tar.gz ;;
            *) PIPER_ASSET="" ;;
        esac
        ;;
    *) echo "unsupported system $(uname -s); on Windows use setup.ps1" >&2; exit 2 ;;
esac
PLAT="$OS-$ARCH"

SUDO=""
if [ "$(id -u)" != 0 ] && command -v sudo >/dev/null 2>&1; then SUDO=sudo; fi

PROBLEMS=""
step() { printf '\033[36m==> %s\033[0m\n' "$1"; }
note() { printf '    %s\n' "$1"; }
problem() {
    printf '\033[33m    ! %s\033[0m\n' "$1"
    PROBLEMS="$PROBLEMS
  - $1"
}
fail() { problem "$1"; return 1; }

# A list file's entries: comments, blank lines and stray CRs dropped.
read_list() { sed -e 's/#.*//' -e 's/\r$//' "$1" | awk 'NF { print $1 }'; }

# Download into the cache unless it is there already. Fails when offline
# and missing. Partial downloads resume.
get_cached() {
    [ -f "$2" ] && return 0
    [ "$OFFLINE" = 1 ] && return 1
    mkdir -p "$(dirname "$2")"
    note "downloading $1"
    curl -fL --retry 3 -C - --progress-bar -o "$2.part" "$1" || return 1
    mv -f "$2.part" "$2"
}

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

# Check a download against checksums.txt. A file that doesn't match is
# deleted, so the next run fetches it afresh. With "required" a file with
# no checksum is refused too; otherwise it is only warned about.
# (sh has no locals, hence the v_ names: callers' own variables survive.)
verify() {
    v_name=$(basename "$1")
    v_want=$(read_list_pairs "$HERE/checksums.txt" | awk -v n="$v_name" '$2 == n { print $1 }')
    if [ -z "$v_want" ]; then
        [ "${2:-}" = required ] && { problem "$v_name has no checksum in setup/checksums.txt"; return 1; }
        note "warning: $v_name has no checksum in setup/checksums.txt; not verified"
        return 0
    fi
    v_got=$(sha256 "$1")
    [ "$v_got" = "$v_want" ] && return 0
    rm -f "$1"
    problem "$v_name failed its checksum (expected $v_want, got $v_got); removed it from the cache"
    return 1
}

# checksums.txt's lines, comments and blank lines dropped, both fields kept.
read_list_pairs() { sed -e 's/#.*//' -e 's/\r$//' "$1" | awk 'NF >= 2 { print $1, $2 }'; }

same_text() {
    [ -f "$1" ] && [ -f "$2" ] && [ "$(tr -d '\r' <"$1")" = "$(tr -d '\r' <"$2")" ]
}

size() { wc -c <"$1" | tr -d ' '; }

# ---------------------------------------------------------------- Ollama

OLLAMA=""
find_ollama() {
    for p in "$(command -v ollama 2>/dev/null)" /usr/local/bin/ollama "$HOME/.local/bin/ollama" \
        /Applications/Ollama.app/Contents/Resources/ollama "$HOME/Applications/Ollama.app/Contents/Resources/ollama"; do
        if [ -n "$p" ] && [ -x "$p" ]; then OLLAMA=$p; return 0; fi
    done
    return 1
}

ollama_up() { curl -fsS -m 3 "$OLLAMA_URL/api/version" >/dev/null 2>&1; }

install_ollama() {
    step Ollama
    if ! find_ollama; then
        if [ "$OS" = macos ]; then
            zip="$CACHE/ollama/Ollama-darwin.zip"
            get_cached https://ollama.com/download/Ollama-darwin.zip "$zip" ||
                { fail "Ollama isn't installed and Ollama-darwin.zip isn't cached in $CACHE/ollama"; return; }
            apps=/Applications
            [ -w "$apps" ] || { apps="$HOME/Applications"; mkdir -p "$apps"; }
            note "installing Ollama into $apps"
            ditto -xk "$zip" "$apps" || { fail "unpacking Ollama failed"; return; }
            # Ollama isn't pinned, so the app is checked by its signature.
            if ! codesign --verify --deep --strict "$apps/Ollama.app" 2>/dev/null; then
                rm -rf "$apps/Ollama.app" "$zip"
                fail "Ollama.app isn't validly signed; removed it and its download"; return
            fi
        else
            [ -n "$OLLAMA_ASSET" ] || { fail "no Ollama build for $ARCH; see https://ollama.com/download"; return; }
            archive="$CACHE/ollama/$OLLAMA_ASSET"
            get_cached "https://ollama.com/download/$OLLAMA_ASSET" "$archive" ||
                { fail "Ollama isn't installed and $OLLAMA_ASSET isn't cached in $CACHE/ollama"; return; }
            # Ollama publishes no signature or checksum for this archive;
            # HTTPS from ollama.com is all that vouches for it.
            command -v zstd >/dev/null 2>&1 || install_packages zstd
            command -v zstd >/dev/null 2>&1 || { fail "unpacking Ollama needs zstd; install it and re-run"; return; }
            # Where the official installer puts it, or ~/.local without root.
            prefix=/usr/local run=$SUDO
            if [ ! -w /usr/local ] && [ -z "$SUDO" ]; then prefix="$HOME/.local" run=""; fi
            note "installing Ollama into $prefix"
            $run mkdir -p "$prefix" && zstd -dc "$archive" | $run tar -xf - -C "$prefix" ||
                { fail "unpacking Ollama failed"; return; }
        fi
        find_ollama || { fail "Ollama was unpacked but its program wasn't found"; return; }
    fi
    note "found $OLLAMA"
    if ! ollama_up; then
        note "starting the Ollama server (log: $DATA/ollama.log)"
        mkdir -p "$DATA"
        nohup "$OLLAMA" serve >"$DATA/ollama.log" 2>&1 &
        i=0
        until ollama_up; do
            i=$((i + 1))
            [ $i -gt 60 ] && { fail "the Ollama server did not start within 30 seconds"; return; }
            sleep 0.5
        done
    fi
}

# ---------------------------------------------------------------- shuttle

install_packages() {
    [ "$OFFLINE" = 1 ] && return 1
    if command -v apt-get >/dev/null 2>&1; then $SUDO apt-get update -q && $SUDO apt-get install -y "$@"
    elif command -v dnf >/dev/null 2>&1; then $SUDO dnf install -y "$@"
    elif command -v pacman >/dev/null 2>&1; then $SUDO pacman -S --needed --noconfirm "$@"
    elif command -v zypper >/dev/null 2>&1; then $SUDO zypper install -y "$@"
    else return 1
    fi
}

# What the window's audio (ALSA) and a C linker need on Linux.
linux_build_deps() {
    if pkg-config --exists alsa 2>/dev/null && command -v cc >/dev/null 2>&1; then return 0; fi
    note "installing build dependencies (C compiler, pkg-config, ALSA headers)"
    if command -v apt-get >/dev/null 2>&1; then install_packages build-essential pkg-config libasound2-dev
    elif command -v dnf >/dev/null 2>&1; then install_packages gcc pkgconf-pkg-config alsa-lib-devel
    elif command -v pacman >/dev/null 2>&1; then install_packages base-devel pkgconf alsa-lib
    elif command -v zypper >/dev/null 2>&1; then install_packages gcc pkg-config alsa-devel
    fi
    pkg-config --exists alsa 2>/dev/null && command -v cc >/dev/null 2>&1 ||
        fail "the build needs a C compiler, pkg-config and the ALSA development headers"
}

CARGO=""
find_cargo() {
    for p in "$(command -v cargo 2>/dev/null)" "${CARGO_HOME:-$HOME/.cargo}/bin/cargo"; do
        if [ -n "$p" ] && [ -x "$p" ]; then CARGO=$p; return 0; fi
    done
    return 1
}

install_rust() {
    if [ "$OS" = macos ] && ! xcode-select -p >/dev/null 2>&1; then
        xcode-select --install 2>/dev/null
        fail "Rust needs Apple's command line tools; finish their install, then re-run"
        return 1
    fi
    note "installing Rust (rustup)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
}

install_shuttle() {
    step shuttle
    bin_cache="$CACHE/bin/$PLAT/shuttle"
    if ! find_cargo && [ ! -f "$bin_cache" ] && [ "$OFFLINE" = 0 ]; then
        install_rust && find_cargo
    fi

    if [ -z "$CARGO" ]; then
        [ -f "$bin_cache" ] ||
            { fail "no Rust toolchain to build with, and no prebuilt shuttle for $PLAT in the cache"; return; }
        # No toolchain: use the program a previous run on this kind of machine built.
        mkdir -p "$HOME/.local/bin"
        cp -f "$bin_cache" "$HOME/.local/bin/shuttle" && chmod +x "$HOME/.local/bin/shuttle"
        note "installed the cached build as ~/.local/bin/shuttle"
        case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *)
            PATH="$PATH:$HOME/.local/bin"
            problem "add ~/.local/bin to your PATH to run shuttle" ;;
        esac
        return 0
    fi

    [ "$OS" = linux ] && { linux_build_deps || return 1; }

    # The crates are vendored into the cache so the build needs no network,
    # here or on the next machine. Refreshed when Cargo.lock changes.
    vendor="$CACHE/vendor" stamp="$CACHE/vendor.lock" lock="$REPO/Cargo.lock"
    if ! same_text "$stamp" "$lock" && [ "$OFFLINE" = 0 ]; then
        note "vendoring crates into the cache"
        "$CARGO" vendor --quiet --locked --manifest-path "$REPO/Cargo.toml" "$vendor" >/dev/null ||
            { fail "cargo vendor failed"; return; }
        cp -f "$lock" "$stamp"
    fi
    note "building (the first build takes a few minutes)"
    if same_text "$stamp" "$lock"; then
        "$CARGO" install --path "$REPO" --features gui --locked --offline --target-dir "$CACHE/target/$PLAT" \
            --config "source.crates-io.replace-with='vendored'" --config "source.vendored.directory='$vendor'"
    else
        problem "no vendored crates match Cargo.lock; building from cargo's own download cache"
        "$CARGO" install --path "$REPO" --features gui --locked --offline --target-dir "$CACHE/target/$PLAT"
    fi || { fail "the build failed"; return; }
    mkdir -p "$(dirname "$bin_cache")"
    cp -f "${CARGO_HOME:-$HOME/.cargo}/bin/shuttle" "$bin_cache"
    note "cached the build for other $PLAT machines"
}

SHUTTLE=""
find_shuttle() {
    for p in "$(command -v shuttle 2>/dev/null)" "${CARGO_HOME:-$HOME/.cargo}/bin/shuttle" "$HOME/.local/bin/shuttle"; do
        if [ -n "$p" ] && [ -x "$p" ]; then SHUTTLE=$p; return 0; fi
    done
    return 1
}

# A Shuttle.app in ~/Applications, so the window can be opened from
# Spotlight, Launchpad or the Dock with no terminal beside it (the macOS
# counterpart of setup.ps1's Start menu entry). Rewritten on every run, so
# it follows the shuttle that was just installed.
install_mac_app() {
    app="$HOME/Applications/Shuttle.app"
    note "adding $app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" || { fail "could not create $app"; return; }

    cat >"$app/Contents/Info.plist" <<EOF || { fail "could not write $app"; return; }
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Shuttle</string>
    <key>CFBundleDisplayName</key><string>Shuttle</string>
    <key>CFBundleIdentifier</key><string>com.beardo.shuttle</string>
    <key>CFBundleExecutable</key><string>shuttle-gui</string>
    <key>CFBundleIconFile</key><string>shuttle</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

    # Apps opened from Finder get only /usr/bin:/bin:/usr/sbin:/sbin, which
    # would leave run_command without Homebrew or ~/.local/bin; take PATH
    # from the user's login shell instead. exec keeps one process, so the
    # Dock icon belongs to shuttle itself.
    cat >"$app/Contents/MacOS/shuttle-gui" <<EOF || { fail "could not write $app"; return; }
#!/bin/sh
# Written by beardo-shuttle's setup/setup.sh; re-run it to refresh.
login_path=\$("\${SHELL:-/bin/zsh}" -lc 'printf "\\n%s\\n" "\$PATH"' 2>/dev/null </dev/null | tail -n 1)
PATH="\${login_path:-\$PATH}:\$HOME/.local/bin:\${CARGO_HOME:-\$HOME/.cargo}/bin:/opt/homebrew/bin:/usr/local/bin"
export PATH
shuttle='$SHUTTLE'
[ -x "\$shuttle" ] || shuttle=\$(command -v shuttle) || shuttle=shuttle
log="\$HOME/Library/Application Support/beardo-shuttle"
mkdir -p "\$log"
cd "\$HOME" || exit 1
exec "\$shuttle" --gui "\$@" </dev/null >/dev/null 2>"\$log/gui.log"
EOF
    chmod +x "$app/Contents/MacOS/shuttle-gui"

    # The icon, from the repo's PNG, with the tools every Mac has.
    icon="$REPO/assets/icon.png"
    if [ -f "$icon" ] && set_dir=$(mktemp -d); then
        iconset="$set_dir/shuttle.iconset" icon_ok=1
        mkdir "$iconset" || icon_ok=0
        for s in 16 32 128 256; do
            [ "$icon_ok" = 1 ] || break
            sips -z $s $s "$icon" --out "$iconset/icon_${s}x${s}.png" >/dev/null &&
                sips -z $((s * 2)) $((s * 2)) "$icon" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null ||
                icon_ok=0
        done
        [ "$icon_ok" = 1 ] && iconutil -c icns "$iconset" -o "$app/Contents/Resources/shuttle.icns" ||
            problem "could not make Shuttle.app's icon; it will have the generic one"
        rm -rf "$set_dir"
    fi
    # Let Finder and Spotlight see the new icon and contents.
    touch "$app"
}

# ---------------------------------------------------------------- Piper

install_piper() {
    step "Piper and voices"
    piper="$DATA/piper"
    if [ -x "$piper/piper" ]; then
        note "found $piper/piper"
    else
        [ -n "$PIPER_ASSET" ] || { fail "no Piper build for $ARCH"; return; }
        archive="$CACHE/piper/$PIPER_ASSET"
        get_cached "$PIPER_RELEASE/$PIPER_ASSET" "$archive" ||
            { fail "Piper isn't installed and $PIPER_ASSET isn't cached in $CACHE/piper"; return; }
        verify "$archive" required || return
        mkdir -p "$DATA"
        tar -xzf "$archive" -C "$DATA" || { fail "unpacking Piper failed"; return; }   # holds a piper/ folder
        [ -x "$piper/piper" ] || { fail "unpacking Piper left no $piper/piper"; return; }
        note "installed into $piper"
    fi

    mkdir -p "$piper/voices"
    for name in $(read_list "$HERE/voices.txt"); do
        loc=${name%%-*} rest=${name#*-}
        speaker=${rest%-*} quality=${rest##*-}
        if [ "$loc" = "$name" ] || [ "$speaker" = "$rest" ]; then
            problem "voice $name isn't <locale>-<speaker>-<quality>"; continue
        fi
        url="$VOICES/${loc%%_*}/$loc/$speaker/$quality/$name"
        ok=1
        for ext in .onnx .onnx.json; do
            dest="$piper/voices/$name$ext"
            [ -f "$dest" ] && continue
            cached="$CACHE/voices/$name$ext"
            if ! get_cached "$url$ext" "$cached"; then ok=0
            elif verify "$cached"; then cp "$cached" "$dest"
            else ok=2
            fi
        done
        case $ok in
            1) note "voice $name" ;;
            0) problem "voice $name: not downloaded and not in the cache" ;;
        esac
    done
}

# ---------------------------------------------------------------- models

STORE=${OLLAMA_MODELS:-$HOME/.ollama/models}
# The official Linux installer runs Ollama as its own user, with the models
# under that user's home.
if [ -z "${OLLAMA_MODELS:-}" ] && [ ! -d "$STORE" ] && [ -d /usr/share/ollama/.ollama/models ]; then
    STORE=/usr/share/ollama/.ollama/models
fi

# Where Ollama keeps a model's manifest, relative to its models folder.
manifest_path() {
    base=$1 tag=latest
    case "${1##*/}" in *:*) tag=${1##*:} base=${1%:*} ;; esac
    case "$base" in
        */*/*) ;;
        */*) case "${base%%/*}" in *.*) ;; *) base="registry.ollama.ai/$base" ;; esac ;;
        *) base="registry.ollama.ai/library/$base" ;;
    esac
    echo "manifests/$base/$tag"
}

# Copy one model (manifest and blobs) between models folders, skipping
# blobs already there. The manifest goes last, so a copy cut short is not
# mistaken for a model. Fails when the source doesn't have it.
copy_model() {
    rel=$(manifest_path "$1") from=$2 to=$3 run=""
    [ -f "$from/$rel" ] || return 1
    mkdir -p "$to" 2>/dev/null
    [ -w "$to" ] || run=$SUDO
    for digest in $(grep -o 'sha256:[0-9a-f]\{64\}' "$from/$rel" | sort -u); do
        blob="blobs/sha256-${digest#sha256:}"
        if [ -f "$to/$blob" ] && [ "$(size "$to/$blob")" = "$(size "$from/$blob")" ]; then continue; fi
        $run mkdir -p "$to/blobs" &&
            $run cp -f "$from/$blob" "$to/$blob.part" &&
            $run mv -f "$to/$blob.part" "$to/$blob" || return 1
    done
    $run mkdir -p "$(dirname "$to/$rel")" && $run cp -f "$from/$rel" "$to/$rel"
}

has_model() { curl -fsS -m 30 -d "{\"model\":\"$1\"}" "$OLLAMA_URL/api/show" >/dev/null 2>&1; }

install_models() {
    step models
    list=$MODELS
    [ -n "$list" ] || list=$(read_list "$HERE/models.txt")
    for name in $list; do
        if has_model "$name"; then
            note "$name is installed"
        elif copy_model "$name" "$CACHE/models" "$STORE" && has_model "$name"; then
            note "$name copied from the cache"
        elif [ "$OFFLINE" = 0 ]; then
            note "pulling $name"
            "$OLLAMA" pull "$name" || { problem "model $name: pull failed"; continue; }
        else
            problem "model $name: not installed and not in the cache"; continue
        fi
        if [ "$NO_EXPORT" = 0 ]; then
            if copy_model "$name" "$STORE" "$CACHE/models"; then note "$name is in the cache"
            else problem "$name: installed, but its files weren't found under $STORE to cache"
            fi
        fi
    done
}

# ---------------------------------------------------------------- main

mode=""; [ "$OFFLINE" = 1 ] && mode=", offline"
echo "beardo-shuttle setup ($PLAT$mode)"
echo "cache: $CACHE"

[ "$SKIP_MODELS" = 1 ] || install_ollama || OLLAMA=""
[ "$SKIP_VOICES" = 1 ] || install_piper
[ "$SKIP_BUILD" = 1 ] || install_shuttle
if [ "$SKIP_MODELS" = 0 ]; then
    if [ -n "$OLLAMA" ]; then install_models; else problem "models skipped: Ollama is not available"; fi
fi

if [ "$ALL" = 1 ] && [ "$OFFLINE" = 0 ]; then
    step "other platforms"
    for a in $PIPER_ASSETS; do
        if get_cached "$PIPER_RELEASE/$a" "$CACHE/piper/$a"; then verify "$CACHE/piper/$a" required
        else problem "download failed: $a"
        fi
    done
    for a in $OLLAMA_ASSETS; do get_cached "https://ollama.com/download/$a" "$CACHE/ollama/$a" || problem "download failed: $a"; done
fi

if find_shuttle; then
    step check
    [ -f "$CONFIG" ] || "$SHUTTLE" init
    "$SHUTTLE" say --voices
    "$SHUTTLE" models
    [ "$OS" = macos ] && install_mac_app
fi

echo
if [ -z "$PROBLEMS" ]; then
    printf '\033[32mDone. Run `shuttle` for the REPL or `shuttle --gui` for the window.\033[0m\n'
else
    printf '\033[33mFinished with problems:\033[0m%s\n' "$PROBLEMS"
    exit 1
fi
