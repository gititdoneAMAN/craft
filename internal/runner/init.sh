#!/bin/sh
# Entry point inside the test container. POSIX sh only: images use busybox ash or dash.
# Exit codes: 0 passed, 1 tests failed, 90 compile failed, 91 craft setup error,
# 92 volume incomplete (the runner refills it and tries again).

die() { echo "craft: $1" >&2; exit 91; }

# Volumes are filled once. Without this marker the copy was interrupted.
[ -f "$TESTER_DIR/.craft-complete" ] || exit 92
for d in /craft/data /craft/assets/*; do
    [ ! -d "$d" ] || [ -f "$d/.craft-complete" ] || exit 92
done

APP="$CODECRAFTERS_REPOSITORY_DIR"
[ -n "$APP" ] && [ "$APP" != "/" ] || die "bad repository dir"
mkdir -p "$APP" || die "cannot create $APP"

# The image has starter code baked in. Replace it completely, so files the user deleted stay deleted.
find "$APP" -mindepth 1 -maxdepth 1 -exec rm -rf {} + || die "cannot clear $APP"
cp -R /craft/src/. "$APP" || die "cannot copy submission"

# Cached build output must look older than the sources, or make-style tools skip rebuilding.
find "$APP" -type f -exec touch {} + || die "cannot touch sources"
if [ -d /app-cached ]; then
    cp -p -R /app-cached/. "$APP" || die "cannot restore cached dependencies"
fi

cd "$APP" || die "cannot enter $APP"

compile=""
if [ -f .codecrafters/compile.sh ]; then
    compile="$APP/.codecrafters/compile.sh"
elif [ -f /codecrafters-precompile.sh ]; then
    compile=/codecrafters-precompile.sh
fi
if [ -n "$compile" ]; then
    prefix=$(printf '\033[33m[compile]\033[0m ')
    # No pipefail in POSIX sh, so the exit code travels through a file.
    { /bin/sh "$compile" 2>&1; echo $? > /craft/compile.status; } | sed "s/^/$prefix/"
    [ "$(cat /craft/compile.status)" = 0 ] || exit 90
fi

if [ -f .codecrafters/run.sh ]; then
    cp .codecrafters/run.sh your_program.sh || die "cannot install run.sh"
fi
[ -f your_program.sh ] && chmod +x your_program.sh

if [ "$CRAFT_PREPARE_ONLY" = "1" ]; then
    echo "__CRAFT_CONTAINER_READY__"
    while read _craft_wait; do :; done
    exit 0
fi

exec "$TESTER_DIR/test.sh"
