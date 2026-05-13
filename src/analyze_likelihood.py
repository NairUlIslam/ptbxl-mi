import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import load_data, MI_CODES, parse_scp_codes

def analyze_likelihoods():
    df = load_data()
    
    print("\n--- Likelihood Analysis for MI Codes ---")
    
    vals = []
    
    rows = df["scp_codes"].to_list()
    for r in rows:
        try:
            d = parse_scp_codes(r)
            if not d:
                continue
            
            # Check for MI keys
            for k, v in d.items():
                if k in MI_CODES:
                    vals.append(v)
        except ValueError:
            continue
            
    if not vals:
        print("No MI codes found? Check logic.")
        return

    import numpy as np
    v_arr = np.array(vals)
    
    print(f"Total MI Mentions: {len(v_arr)}")
    print(f"Min: {v_arr.min()}")
    print(f"Max: {v_arr.max()}")
    print(f"Mean: {v_arr.mean():.2f}")
    
    print("\nHistogram:")
    hist, bins = np.histogram(v_arr, bins=[0, 15, 35, 50, 80, 101])
    # 0-15, 15-35, 35-50, 50-80, 80-100
    labels = ["0-14 (Low)", "15-34", "35-49", "50-79", "80-100 (Strong)"]
    
    for l, val in zip(labels, hist):
        pct = val / len(v_arr) * 100
        print(f" {l:<15}: {val:>5} ({pct:.1f}%)")
        
    n_strict = (v_arr >= 80).sum()
    print(f"\nStrict Definition (>=80): {n_strict} ({n_strict/len(v_arr)*100:.1f}%)")

if __name__ == "__main__":
    analyze_likelihoods()
