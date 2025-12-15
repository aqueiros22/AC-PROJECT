#!/usr/bin/env python3
"""
Season 11 Award Predictions Generator
Generates top 10 predictions for each award and saves to CSV files.
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np

# Suppress warnings and matplotlib display
warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

from data_understanding import load_datasets
from data_preparation import (
    aggregate_players_teams,
    merge_players_with_bio,
    merge_awards_with_players,
    merge_awards_with_coaches,
    apply_enhanced_features,
    engineer_award_features,
    apply_universal_filtering,
    apply_award_conditions,
    create_award_samples,
    create_award_datasets,
)
from prediction import (
    run_windowed_feature_selection,
    get_stable_features,
    tune_hyperparameters,
)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

print("=" * 80)
print("🏆 SEASON 11 AWARD PREDICTIONS GENERATOR")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("\n📊 Step 1: Loading datasets...")
datasets = load_datasets()

# Load awards_coaches separately (not included in load_datasets)
awards_coaches_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "processed_data",
    "awards_coaches_only.csv",
)
datasets["awards_coaches"] = pd.read_csv(awards_coaches_path)

print("📊 Step 2: Aggregating player data...")
players_teams_df = datasets["players_teams"].copy()
players_aggregated = aggregate_players_teams(players_teams_df)

print("📊 Step 3: Merging with biographical data...")
players_df = datasets["players"].copy()
if "bioID" in players_df.columns:
    players_df = players_df.rename(columns={"bioID": "playerID"})
players_complete = merge_players_with_bio(players_aggregated, players_df)

print("📊 Step 4: Adding award columns...")
player_awards_df = datasets["awards_players"].copy()
player_awards_df["award"] = player_awards_df["award"].replace(
    {"Kim Perrot Sportsmanship": "Kim Perrot Sportsmanship Award"}
)
players_with_awards = merge_awards_with_players(players_complete, player_awards_df)

coaches_df = datasets["coaches"].copy()
coach_awards_df = datasets["awards_coaches"].copy()
coaches_with_awards = merge_awards_with_coaches(coaches_df, coach_awards_df)

print("📊 Step 5: Creating award datasets...")
output_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "treated_csv", "dataset_by_award"
)
os.makedirs(output_dir, exist_ok=True)
award_datasets = create_award_datasets(
    players_with_awards, coaches_with_awards, output_dir
)

print("📊 Step 6: Engineering features...")
award_datasets = apply_enhanced_features(award_datasets)
award_datasets = engineer_award_features(award_datasets)

print("📊 Step 7: Filtering candidates...")
award_datasets = apply_universal_filtering(award_datasets)
award_datasets = apply_award_conditions(award_datasets)

print("📊 Step 8: Creating temporal samples...")
award_samples = create_award_samples(award_datasets, window_size=4)

# ============================================================================
# STEP 2: FEATURE SELECTION
# ============================================================================
print("\n📊 Step 9: Running feature selection...")
windowed_feature_sets, windowed_rankings = run_windowed_feature_selection(award_samples)
stable_features = get_stable_features(windowed_feature_sets, top_n=30)

# ============================================================================
# STEP 3: TRAIN MODELS AND MAKE PREDICTIONS
# ============================================================================
print("\n📊 Step 10: Training models and tuning hyperparameters...")

# Load season 11 roster
season11_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "season_11", "players_teams.csv"
)
season11_roster = pd.read_csv(season11_path)
season11_players = season11_roster["playerID"].unique().tolist()
print(f"📋 Season 11 Roster: {len(season11_players)} players")

# Store all tuned models and predictions
all_tuned_models = {}
season11_predictions = {}

for dataset_name, windows in award_samples.items():
    if len(windows) == 0:
        print(f"\n⚠️ {dataset_name}: No windows available")
        continue

    print(f"\n{'='*80}")
    print(f"🏆 Processing: {dataset_name}")
    print("=" * 80)

    # Use last window for training
    window = windows[-1]
    train_df = window["train_df"].copy()

    # Determine ID column
    is_coach_award = "coach" in dataset_name.lower()
    id_col = "coachID" if is_coach_award else "playerID"

    if id_col not in train_df.columns:
        print(f"⚠️ Missing {id_col} column - skipping")
        continue

    # Get target column
    target_cols = [c for c in train_df.columns if c.startswith("won_")]
    if not target_cols:
        print("⚠️ No target column found - skipping")
        continue
    target_col = target_cols[0]

    # Get features
    feature_cols = [c for c in stable_features if c in train_df.columns]
    if len(feature_cols) < 5:
        print(f"⚠️ Only {len(feature_cols)} features available - skipping")
        continue

    # Prepare training data
    X_train = train_df[feature_cols].copy().fillna(train_df[feature_cols].median())
    y_train = train_df[target_col].copy()

    if len(y_train.unique()) < 2:
        print("⚠️ Only one class in training data - skipping")
        continue

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print(f"   Training samples: {len(X_train)}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Positive rate: {y_train.mean():.3f}")

    # Tune hyperparameters
    try:
        tuned_models, tuning_results = tune_hyperparameters(
            X_train_scaled, y_train, n_iter=8, cv=2, verbose=0
        )
        all_tuned_models[dataset_name] = tuned_models
    except Exception as e:
        print(f"⚠️ Tuning failed: {str(e)[:50]}")
        continue

    if not tuned_models:
        print("⚠️ No models successfully tuned - skipping")
        continue

    # Select best model based on F1 score from tuning
    best_model_name = None
    best_score = -1
    for result in tuning_results:
        if result.get("best_score", 0) > best_score:
            best_score = result.get("best_score", 0)
            best_model_name = result.get("model")

    if not best_model_name:
        best_model_name = list(tuned_models.keys())[0]

    model = tuned_models[best_model_name]
    print(f"   Best model: {best_model_name} (CV F1: {best_score:.3f})")

    # Get candidates for Season 11
    if is_coach_award:
        candidates = train_df.copy()
        print(f"   Using {len(candidates)} historical coaches")
    else:
        candidates = train_df[train_df[id_col].isin(season11_players)].copy()
        if len(candidates) == 0:
            print(f"⚠️ No Season 11 players with historical data - skipping")
            continue

    # Get most recent stats for each candidate
    candidates = candidates.sort_values("year", ascending=False)
    latest_stats = candidates.groupby(id_col).first().reset_index()

    print(f"   Candidates with history: {len(latest_stats)}")

    # Prepare prediction features
    X_predict = latest_stats[feature_cols].copy().fillna(0)
    X_predict_scaled = scaler.transform(X_predict)

    # Make predictions
    try:
        probas = model.predict_proba(X_predict_scaled)[:, 1]
    except (AttributeError, IndexError):
        probas = model.predict(X_predict_scaled).astype(float)

    # Create ranking
    latest_stats["predicted_prob"] = probas
    latest_stats["predicted_rank"] = (
        latest_stats["predicted_prob"].rank(ascending=False, method="min").astype(int)
    )

    # Get top 10
    top_10 = latest_stats.nlargest(10, "predicted_prob")[
        [id_col, "predicted_prob", "predicted_rank"]
    ]

    print(f"\n   📊 TOP 10 PREDICTED CANDIDATES ({best_model_name}):")
    print("   " + "-" * 50)
    for i, (_, row) in enumerate(top_10.iterrows(), 1):
        print(f"   {i:2d}. {row[id_col]:20s} (prob: {row['predicted_prob']:.4f})")

    season11_predictions[dataset_name] = top_10

# ============================================================================
# STEP 4: SAVE TO CSV
# ============================================================================
if season11_predictions:
    s11_output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "season_11_predictions"
    )
    os.makedirs(s11_output_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("💾 SAVING SEASON 11 PREDICTIONS TO CSV FILES")
    print("=" * 80)

    for award, top_10 in season11_predictions.items():
        filename = f"{award}_season11_top10.csv"
        filepath = os.path.join(s11_output_dir, filename)
        top_10.to_csv(filepath, index=False)
        print(f"   ✅ Saved: {filename}")

    # Combined file
    combined_predictions = []
    for award, top_10 in season11_predictions.items():
        top_10_copy = top_10.copy()
        top_10_copy["award"] = award
        combined_predictions.append(top_10_copy)

    combined_df = pd.concat(combined_predictions, ignore_index=True)
    combined_filepath = os.path.join(s11_output_dir, "all_awards_season11_top10.csv")
    combined_df.to_csv(combined_filepath, index=False)
    print(f"   ✅ Saved combined file: all_awards_season11_top10.csv")

    print(f"\n📁 All predictions saved to: {s11_output_dir}")
    print(f"📊 Total awards predicted: {len(season11_predictions)}")
else:
    print("\n⚠️ No predictions were generated.")

print("\n" + "=" * 80)
print("✅ SEASON 11 PREDICTION GENERATION COMPLETE")
print("=" * 80)
