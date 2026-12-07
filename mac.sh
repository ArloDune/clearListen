#!/usr/bin/env bash
# Clear Listen helper for macOS (Apple Silicon or Intel).
#
#   ./mac.sh setup     install the build tools (Homebrew packages, JDK 17, Buildozer)
#   ./mac.sh test      run the DSP/engine tests
#   ./mac.sh desktop   try the app on this Mac (wear headphones)
#   ./mac.sh build     run the tests, then build the debug APK into bin/
#   ./mac.sh install   install the APK on a USB-connected phone and show its log
#
# Everything Python lives in two folders next to this script (.venv-build,
# .venv-desktop); delete them to start over. Buildozer keeps the Android
# SDK/NDK in ~/.buildozer (about 8 GB after the first build).
set -euo pipefail
cd "$(dirname "$0")"

PY_FORMULA=python@3.13
BREW_PKGS=(autoconf automake libtool pkg-config cmake openssl@3 gettext openjdk@17 "$PY_FORMULA")
BUILD_PKGS=("buildozer==1.6.0" setuptools "Cython<3.1" numpy pytest)
DESKTOP_PKGS=("kivy[base]==2.3.2" numpy sounddevice)

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*" >&2; exit 1; }

need_clt() {
  if ! xcode-select -p >/dev/null 2>&1; then
    xcode-select --install >/dev/null 2>&1 || true
    die "Installing Apple's Command Line Tools in a separate window. Run './mac.sh setup' again when it finishes."
  fi
}

need_brew() {
  command -v brew >/dev/null 2>&1 && return
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [ -x "$b" ]; then eval "$("$b" shellenv)"; return; fi
  done
  die "Homebrew is needed. Install it from https://brew.sh, then run './mac.sh setup' again."
}

tool_env() {
  need_brew
  export JAVA_HOME
  JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
  local gettext_bin
  gettext_bin="$(brew --prefix gettext)/bin"
  export PATH="$JAVA_HOME/bin:$gettext_bin:$PATH"
  PY="$(brew --prefix "$PY_FORMULA")/bin/python3.13"
  [ -x "$PY" ] || die "Python 3.13 from Homebrew not found. Run './mac.sh setup' first."
}

make_venv() {   # make_venv DIR PACKAGE...
  local dir=$1; shift
  [ -x "$dir/bin/python" ] || "$PY" -m venv "$dir"
  "$dir/bin/python" -m pip install -q --upgrade pip
  "$dir/bin/python" -m pip install -q "$@"
}

need_build_venv() {
  [ -x .venv-build/bin/buildozer ] || die "Build tools not installed yet. Run './mac.sh setup' first."
  # shellcheck disable=SC1091
  source .venv-build/bin/activate
}

cmd_setup() {
  need_clt
  need_brew
  say "Installing Homebrew packages: ${BREW_PKGS[*]}"
  brew install "${BREW_PKGS[@]}"
  tool_env
  say "Java: $("$JAVA_HOME/bin/java" -version 2>&1 | head -1)"
  say "Creating .venv-build with Buildozer"
  make_venv .venv-build "${BUILD_PKGS[@]}"
  say "Done. Next: './mac.sh build' (the first build downloads the Android SDK/NDK: 20-40 min)."
}

cmd_test() {
  tool_env
  need_build_venv
  say "Running tests"
  python -m pytest tests -q
}

cmd_desktop() {
  tool_env
  say "Preparing .venv-desktop (Kivy, numpy, sounddevice)"
  make_venv .venv-desktop "${DESKTOP_PKGS[@]}"
  say "Starting Clear Listen. Plug in headphones first; macOS will ask for microphone access."
  .venv-desktop/bin/python main.py
}

cmd_build() {
  cmd_test
  # python-for-android builds each CPU type in android.archs in turn and runs
  # `python -m venv` on the same helper venv each time. Its patched ensurepip
  # hides site-packages, so the second pass writes Python's bundled pip over the
  # newer pip the first pass upgraded to, leaving two versions mixed
  # ("cannot import name 'capture_logging'"). Holding pip at the bundled version
  # (25.3 in Python 3.14.2, which the pinned p4a commit builds) keeps every pass
  # identical. The helper venv is recreated on each build, so drop any copy an
  # earlier run left broken.
  mkdir -p .buildozer
  printf 'pip==25.3\n' > .buildozer/pip-constraints.txt
  export PIP_CONSTRAINT="$PWD/.buildozer/pip-constraints.txt"
  rm -rf .buildozer/android/platform/build-*/build/venv
  say "Building the debug APK (log: build.log)"
  if ! buildozer -v android debug 2>&1 | tee build.log; then
    die "The build failed. The error is near the end of build.log (search for 'ERROR' or 'Traceback')."
  fi
  local apk
  # shellcheck disable=SC2012
  apk="$(ls -t bin/*.apk 2>/dev/null | head -1 || true)"
  [ -n "$apk" ] || die "No APK in bin/. Check the end of build.log for the error."
  say "APK ready: $apk"
}

cmd_install() {
  tool_env
  need_build_venv
  ls bin/*.apk >/dev/null 2>&1 || die "No APK yet. Run './mac.sh build' first."
  say "Installing on the USB-connected phone (USB debugging must be on), then showing its log."
  say "Press Ctrl+C to stop the log."
  buildozer android deploy run logcat 2>&1 | grep --line-buffered -i -E "python|clearlisten|AndroidRuntime"
}

case "${1:-}" in
  setup) cmd_setup ;;
  test) cmd_test ;;
  desktop) cmd_desktop ;;
  build) cmd_build ;;
  install) cmd_install ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
