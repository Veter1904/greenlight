#!/usr/bin/env bash
# Are all gamepads seen when they are virtual devices? Usage: run.sh <electron binary> <library with padsplit.c>
# (needs xvfb-run, /dev/uinput, the joydev module and read access to new /dev/input devices).
# The first case has no fix and has to miss a gamepad, otherwise the test proves nothing.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
electron="$1"
library="$(realpath "$2")"
failed=0

# run_case <name> <library or empty> <seconds until the wired gamepad is connected> -> $log, $found
run_case(){
    local pads pid
    log="$(mktemp)"
    python3 "$here/pads.py" "$3" 16 > "$log.pads" 2>&1 &
    pads=$!
    sleep 2
    if [ "$3" = 0 ]; then
        for js in /sys/class/input/js*; do echo "   $(readlink -f "$js") $(cat "$js/device/name")"; done
    fi

    LD_PRELOAD="$2" "$electron" --no-sandbox --ozone-platform=x11 --user-data-dir="$(mktemp -d)" "$here" > "$log" 2>&1 &
    pid=$!
    wait "$pads"
    kill -KILL "$pid" 2> /dev/null
    wait "$pid" 2> /dev/null
    found="$(grep -a -c "PRESSED.*mapping=standard" "$log")"
    echo "== $1: $found of 2 gamepads"
    grep -a "READY\|PRESSED" "$log" | sed 's/^/   /'
    if ! grep -q PADS "$log.pads" || ! grep -aq READY "$log"; then
        echo "FAILED: the test itself did not start"; cat "$log.pads"; tail -20 "$log"; failed=1
    fi
}

run_case "without the fix" "" 0
if [ "$found" -ge 2 ]; then echo "FAILED: both gamepads work without the fix"; failed=1; fi

run_case "with the fix" "$library" 0
if [ "$found" -ne 2 ]; then echo "FAILED: a gamepad is missing"; tail -20 "$log"; failed=1; fi

run_case "with the fix, the wired one is connected while the app runs" "$library" 9
if [ "$found" -ne 2 ]; then echo "FAILED: a gamepad is missing"; tail -20 "$log"; failed=1; fi

exit $failed
