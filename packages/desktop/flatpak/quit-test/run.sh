#!/usr/bin/env bash
# Does the app close without a crash when D-Bus goes away first? Usage: run.sh <electron binary> <calmquit.so>
# (needs xvfb-run and dbus-daemon). The first case has no fix and has to crash, otherwise the test proves nothing.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
electron="$1"
library="$(realpath "$2")"
failed=0

# run_case <name> <library or empty> <term: also ask the app to stop, as Steam does> -> $code, $log, $took
run_case(){
    log="$(mktemp)"
    local bus address buspid pid
    bus="$(mktemp)"
    dbus-daemon --session --fork --print-address=1 --print-pid=1 > "$bus"
    address="$(sed -n 1p "$bus")"
    buspid="$(sed -n 2p "$bus")"

    DBUS_SESSION_BUS_ADDRESS="$address" LD_PRELOAD="$2" "$electron" --no-sandbox --ozone-platform=x11 --user-data-dir="$(mktemp -d)" "$here" > "$log" 2>&1 &
    pid=$!
    for _ in $(seq 1 60); do grep -q READY "$log" && break; sleep 0.5; done
    sleep 3

    local start=$SECONDS
    kill -KILL "$buspid"
    if [ "$3" = term ]; then kill -TERM "$pid" 2> /dev/null; fi
    ( sleep 20; kill -KILL "$pid" 2> /dev/null ) &
    local guard=$!
    wait "$pid"
    code=$?
    took=$((SECONDS - start))
    kill "$guard" 2> /dev/null
    echo "== $1: exit code $code after ${took}s"
    grep -a "READY\|NORMAL QUIT\|D-Bus connection\|FATAL" "$log" | sed 's/^/   /' | head -5
}

run_case "without the fix, D-Bus goes away" "" no
if ! grep -q READY "$log" || [ "$code" -lt 128 ] || [ "$code" -eq 137 ]; then
    echo "FAILED: the crash did not happen without the fix"; tail -20 "$log"; failed=1
fi

run_case "with the fix, D-Bus goes away" "$library" no
if ! grep -q READY "$log" || [ "$code" -ne 0 ] || [ "$took" -gt 8 ]; then
    echo "FAILED: the app did not close normally"; tail -20 "$log"; failed=1
fi

for try in 1 2 3; do
    run_case "with the fix, D-Bus goes away and the app is asked to stop ($try)" "$library" term
    if ! grep -q READY "$log" || [ "$code" -ne 0 ] || [ "$took" -gt 8 ]; then
        echo "FAILED: the app did not close normally"; tail -20 "$log"; failed=1
    fi
done

exit $failed
