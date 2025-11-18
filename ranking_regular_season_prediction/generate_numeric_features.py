#!/usr/bin/env python3
"""
Generate numeric-only team features CSV for ranking model.
Saves: ranking_regular_season_prediction/teams_numeric_features.csv
"""
from pathlib import Path
import pandas as pd
import numpy as np
import sys

repo_root = Path(__file__).resolve().parent.parent
# Prefer engineered features if present
candidates = [
    repo_root / 'ranking_regular_season_prediction' / 'teams_features.csv',
    repo_root / 'processed_data' / 'teams.csv'
]
teams_path = None
for p in candidates:
    if p.exists():
        teams_path = p
        break

if teams_path is None:
    print("Error: neither teams_features.csv nor processed_data/teams.csv was found. Searched:\n", '\n'.join(str(p) for p in candidates))
    sys.exit(2)

print(f"Loading teams from: {teams_path}")
df = pd.read_csv(teams_path)

# Prepare GP safely
if 'GP' in df.columns:
    GP = df['GP'].replace(0, np.nan)
else:
    GP = pd.Series(np.nan, index=df.index)

# Derived per-game and percent features
# Points per game
df['pts_for'] = df.get('o_pts', np.nan) / GP
df['pts_against'] = df.get('d_pts', np.nan) / GP
# Point differential per game
df['pts_diff_per_game'] = (df.get('o_pts', np.nan) - df.get('d_pts', np.nan)) / GP

# Shooting percentages
df['fg_pct'] = df.get('o_fgm', np.nan) / df.get('o_fga', np.nan)
df['ft_pct'] = df.get('o_ftm', np.nan) / df.get('o_fta', np.nan)
df['three_pct'] = df.get('o_3pm', np.nan) / df.get('o_3pa', np.nan)

# Rebounds / assists / turnovers per game
# Note: original teams table uses o_reb and d_reb as totals; adjust per game
if 'o_reb' in df.columns:
    df['off_reb_per_game'] = df['o_reb'] / GP
if 'd_reb' in df.columns:
    df['def_reb_per_game'] = df['d_reb'] / GP
if 'o_asts' in df.columns:
    df['asts_per_game'] = df['o_asts'] / GP
if 'o_to' in df.columns:
    df['turnovers_per_game'] = df['o_to'] / GP

# Home win rate
if 'homeW' in df.columns and 'homeL' in df.columns:
    home_games = df['homeW'] + df['homeL']
    df['home_win_rate'] = df['homeW'] / home_games.replace(0, np.nan)

# Conference win rate
if 'confW' in df.columns and 'confL' in df.columns:
    conf_games = df['confW'] + df['confL']
    df['conf_win_rate'] = df['confW'] / conf_games.replace(0, np.nan)

# Overall win rate
if 'won' in df.columns:
    df['win_rate'] = df['won'] / GP

# Recommended numeric-only columns
numeric_cols = [
    'year',
    'tmID',
    'confID',
    'pts_for',
    'pts_against',
    'pts_diff_per_game',
    'fg_pct',
    'ft_pct',
    'three_pct',
    'off_reb_per_game',
    'def_reb_per_game',
    'asts_per_game',
    'turnovers_per_game',
    'home_win_rate',
    'conf_win_rate',
    'win_rate',
    'won'
]

existing = [c for c in numeric_cols if c in df.columns]
missing = [c for c in numeric_cols if c not in df.columns]
if missing:
    print("Warning: the following recommended numeric columns are missing and will be omitted:\n", missing)

out_df = df[existing].copy()
# Ensure numeric dtype for numeric-like columns (coerce when possible)
for c in out_df.columns:
    if out_df[c].dtype == object:
        try:
            out_df[c] = pd.to_numeric(out_df[c], errors='coerce')
        except Exception:
            pass

out_path = repo_root / 'ranking_regular_season_prediction' / 'teams_numeric_features.csv'
out_df.to_csv(out_path, index=False)
print(f"Saved numeric-only features to: {out_path} — shape: {out_df.shape}")
print(out_df.head().to_string())
