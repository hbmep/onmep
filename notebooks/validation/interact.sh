#!/usr/bin/env bash

START_SIMULATOR=${1:-0}

PLOTTER_PID=""
STIM_PID=""

cleanup() {
    if [ -n "$PLOTTER_PID" ]; then
        kill "$PLOTTER_PID" 2>/dev/null || true
        wait "$PLOTTER_PID" 2>/dev/null || true
        PLOTTER_PID=""
    fi

    if [ -n "$STIM_PID" ]; then
        kill "$STIM_PID" 2>/dev/null || true
        wait "$STIM_PID" 2>/dev/null || true
        STIM_PID=""
    fi
}

trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

while true; do
    echo "Starting plotter..."
    python core_plotter.py > plotter.log 2>&1 &
    PLOTTER_PID=$!

    if [ "$START_SIMULATOR" -ne 0 ]; then
        echo "Starting node stimulator..."
        python node_stimulator.py > stimulator.log 2>&1 &
        STIM_PID=$!
    fi

    echo "Starting core (foreground)..."
    python core_lsl.py
    status=$?

    echo "Core exited with status $status"

    # Stop when the foreground process was interrupted.
    if [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then
        exit "$status"
    fi

    echo "Stopping background processes..."
    cleanup

    echo "Restarting in 3 seconds..."
    sleep 3
done
