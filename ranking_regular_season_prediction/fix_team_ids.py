#!/usr/bin/env python3
"""
Fix missing tmID and confID in teams_numeric_features.csv by copying from processed_data/teams.csv when possible.
"""
from pathlib import Path
import pandas as pd
import sys

repo_root = Path(__file__).resolve().parent.parent
num_path = repo_root / 'ranking_regular_season_prediction' / 'teams_numeric_features.csv'
orig_path = repo_root / 'processed_data' / 'teams.csv'

if not num_path.exists():
    print(f"Error: numeric features file not found: {num_path}")
    sys.exit(1)
if not orig_path.exists():
    print(f"Warning: original teams file not found: {orig_path} — cannot restore ids")

num_df = pd.read_csv(num_path)
orig_df = pd.read_csv(orig_path) if orig_path.exists() else None

changed = False

for col in ['tmID','confID']:
    if col not in num_df.columns or num_df[col].isna().all():
        if orig_df is not None and col in orig_df.columns:
            # If lengths differ, try to align by year then tmID where possible
            if len(num_df) == len(orig_df):
                num_df[col] = orig_df[col].values
                print(f"Replaced '{col}' from original teams.csv by index alignment.")
                changed = True
            else:
                # try smarter merge by year and tmID if present
                if 'year' in num_df.columns and 'year' in orig_df.columns and 'tmID' in orig_df.columns:
                    # attempt left-join using year and tmID if num_df has tmID but NaN
                    if 'tmID' in num_df.columns:
                        merged = pd.merge(num_df.reset_index(), orig_df[['year','tmID',col]], on=['year','tmID'], how='left')
                        if col in merged.columns:
                            num_df[col] = merged[col].values
                            print(f"Filled '{col}' via merge on ['year','tmID'] where possible.")
                            changed = True
                    else:
                        # fallback: use orig tmID where years match and orig has tmID unique per year
                        mapping = orig_df.groupby('year')[col].first().to_dict()
                        num_df[col] = num_df['year'].map(mapping)
                        print(f"Filled '{col}' by mapping first value per 'year' from original teams.csv.")
                        changed = True
                else:
                    print(f"Cannot reliably restore '{col}' because lengths differ and merge keys missing.")
        else:
            print(f"Original data not available to restore '{col}'.")
    else:
        print(f"Column '{col}' present and not all-NaN; leaving as-is.")

if changed:
    num_df.to_csv(num_path, index=False)
    print(f"Updated file saved: {num_path} — new shape: {num_df.shape}")
else:
    print("No changes made.")

print('\nPreview:')
print(num_df[['tmID','confID']].head().to_string())
