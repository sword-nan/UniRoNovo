#!/bin/bash
set -e

echo "=== Running NovoBench_nine_species_stage2 ==="
python main.py --module stage2 --choice train --config /ai/share/workspace/pengxiong/mass2Stage/yamls/NovoBench_nine_species_stage2.yaml

echo "=== Running NovoBench_seven_species_stage2 ==="
python main.py --module stage2 --choice train --config /ai/share/workspace/pengxiong/mass2Stage/yamls/NovoBench_seven_species_stage2.yaml

echo "=== Running NovoBench_HC_PT_stage2 ==="
python main.py --module stage2 --choice train --config /ai/share/workspace/pengxiong/mass2Stage/yamls/NovoBench_HC_PT_stage2.yaml

echo "✅ All training runs completed."
