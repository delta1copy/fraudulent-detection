"""Generate data/data.csv (5,000 synthetic rows)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from model import rows_to_csv, synthetic_rows

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "data.csv")
    with open(out, "w") as f:
        f.write(rows_to_csv(synthetic_rows()))
    print("wrote", out)
