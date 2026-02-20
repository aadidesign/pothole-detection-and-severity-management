"""
Convert raw custom sensor CSVs (with columns: pc_time, esp_time, az)
into the format expected by the inference pipeline (single column: acc_z, in m/s²).

Usage:
    python convert_custom_data.py

Reads all CSVs from custom_data/, converts them, and writes
ready-to-use files into demo_inputs/.
"""

import pandas as pd
from pathlib import Path

GRAVITY_MS2 = 9.81
INPUT_DIR = Path("custom_data")
OUTPUT_DIR = Path("demo_inputs")

OUTPUT_DIR.mkdir(exist_ok=True)

files = sorted(INPUT_DIR.glob("*.csv"))
if not files:
    print("No CSV files found in custom_data/")
    raise SystemExit(1)

for f in files:
    print(f"\n--- Processing: {f.name} ---")
    df = pd.read_csv(f)
    print(f"  Columns found : {list(df.columns)}")
    print(f"  Rows           : {len(df)}")

    if "az" not in df.columns:
        print(f"  SKIPPED — no 'az' column found")
        continue

    raw = df["az"].astype(float)
    print(f"  az range (raw) : {raw.min():.3f} to {raw.max():.3f}  (likely in g-force)")

    converted = raw * GRAVITY_MS2
    print(f"  acc_z range    : {converted.min():.3f} to {converted.max():.3f}  (now in m/s²)")

    out_df = pd.DataFrame({"acc_z": converted.round(4)})

    safe_name = f.stem.replace(" ", "_").lower() + ".csv"
    out_path = OUTPUT_DIR / safe_name
    out_df.to_csv(out_path, index=False)
    print(f"  Saved to       : {out_path}  ({len(out_df)} rows)")

print("\nDone! You can now run predictions on the converted files.")
print("  Example:")
for f in sorted(OUTPUT_DIR.glob("raw_data_*.csv")):
    print(f"    python -m src.inference {f}")
