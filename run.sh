#!/bin/bash
set -e

echo "Compiling CUDA project..."
make clean && make

echo "Executing GPU batch processor..."
./batch_processor -i data/input -o data/output | tee artifacts/execution_log.txt

echo "Generating viewable JPG previews in data/output/..."
python3 -c "
import glob
from PIL import Image
for p in sorted(glob.glob('data/output/*.pgm')):
    Image.open(p).save(p[:-4] + '.jpg')
"

echo "Execution complete! Log generated at artifacts/execution_log.txt"
