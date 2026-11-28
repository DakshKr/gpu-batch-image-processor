#!/bin/bash
set -e

echo "Compiling CUDA project..."
make clean && make

echo "Executing GPU batch processor..."
./batch_processor -i data/input -o data/output | tee artifacts/execution_log.txt

echo "Execution complete! Log generated at artifacts/execution_log.txt"
