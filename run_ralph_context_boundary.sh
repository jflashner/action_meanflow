#!/bin/bash

cd "$(dirname "$0")"

MAX_ITERS=15
ITER=0

while [ $ITER -lt $MAX_ITERS ]; do
    ITER=$((ITER + 1))
    echo "=================================================="
    echo "Spawning agy Ralph Loop (Context-Noise Boundary Diagnostic) #$ITER..."
    echo "=================================================="

    cat PROMPT_context_boundary.md | agy --dangerously-skip-permissions

    if grep -q "\[x\] \*\*Task 5: Write the verdict" PROMPT_context_boundary.md; then
        echo "✅ Context-noise boundary diagnostic complete. See results/final/context_boundary_analysis.md."
        if command -v osascript &> /dev/null; then
            osascript -e 'display notification "Context-noise boundary diagnostic is complete." with title "agy Ralph Loop"'
        fi
        break
    fi

    echo "Cycle #$ITER complete. Restarting in 3 seconds..."
    sleep 3
done

if [ $ITER -eq $MAX_ITERS ]; then
    echo "⚠️ Reached MAX_ITERS ($MAX_ITERS). Check PROMPT_context_boundary.md and PROGRESS_LOG_boundary.md."
fi
