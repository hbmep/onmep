#!/usr/bin/env bash

while true; do
    echo "Starting $1..."
    python "$@"
    status=$?

    echo "$1 exited with status $status. Restarting in 3 seconds..."
    sleep 3
done
