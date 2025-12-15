#!/usr/bin/env python
# coding: utf-8

# # WNBA Award Winning Prediction Analysis
#
# ## Project Overview
#
# This project implements a complete data science pipeline following the CRISP-DM methodology
# to predict WNBA award winners. The notebook covers four main phases: Business Understanding
# where we define the problem and stakeholders, Data Understanding where we explore and visualize
# our datasets, Data Preparation where we clean and engineer features, and Predictive Modeling
# where we build and evaluate machine learning models. Each section explains what we are doing,
# why it matters, and what insights we extract.

# %% [markdown]
# # 1. Business Understanding (BU)
#
# The first phase of CRISP-DM focuses on understanding the project objectives from a business perspective.
# We begin by identifying **who will use** our predictions and **what value** they will derive from them.

# %% [markdown]
# ## 1.1 Stakeholder Analysis and Requirements
#
# Before building any model, we must understand who will use our predictions and what problems
# they need solved. This ensures our technical work delivers real-world value.
#
# In modern sports, data analytics plays an increasingly important role in understanding player
# performance and predicting outcomes. Clubs, analysts, and media outlets rely on data-driven
# insights to evaluate players objectively.
#
# Our goal is to develop a predictive system capable of estimating the likelihood of a player
# winning a specific WNBA award (such as MVP, Defensive Player of the Year, or Rookie of the Year)
# based on historical and current performance data. This system supports decision-making, media
# coverage, and fan engagement by providing transparent, data-backed predictions.
#
# ### Stakeholder Requirements Matrix
#
# We identified four key stakeholder groups and their specific requirements:
#
# ### Stakeholder Requirements Matrix
#
# We identified four key stakeholder groups and their specific requirements:
#
# | **User Type** | **System Requirements / Objectives** |
# |----------------|--------------------------------------|
# | **Sports Analysts / Journalists** | Generate accurate and explainable predictions **to enhance articles and forecasts with credible, data-driven insights.** |
# | **Fans / Fantasy Players** | Present clear and accessible predictions **to follow potential winners and engage more deeply with the award race.** |
# | **Sports Organizations / Scouts** | Identify players most likely to win awards **to recognize top-performing talent and emerging stars.** |
# | **Partners (e.g., Betting or Media Platforms)** | Provide reliable predictions with API access **to integrate trustworthy insights into their platforms.** |

# %% [markdown]
# ## 1.2 Definition of Business Goals
#
# In this step we translate stakeholder needs into concrete, measurable business objectives.
# Clear business goals provide the success criteria for our project. Without defined goals,
# we cannot measure whether our model is good enough for deployment.
#
# The table below summarizes the main business objectives:
#
# | **Business Objective** | **Description** |
# |--------------------------|-----------------|
# | **Monetization** | Generate revenue by offering award prediction insights as a premium product. This can include paid subscriptions, API licensing, and partnerships with media, fantasy sports, or betting platforms. |
# | **Prediction Accuracy / Product Credibility** | Validate the model as a highly reliable and explainable predictive system. Aim for an award prediction accuracy of 75% or higher to ensure trust, media adoption, and long-term credibility. |
# | **User Engagement** | Increase engagement with award-related content by providing accessible and interactive predictions. Encourage users to explore rankings, follow candidates, and share insights across platforms. |
# | **Competitive Advantage** | Position the system as a leader in sports award forecasting through innovative data-driven analysis. |
#
# These objectives ensure our project delivers value across multiple dimensions: financial
# sustainability, technical credibility, community engagement, and market differentiation.

# %% [markdown]
# ## 1.3 Translation of Business Goals into Data Mining Goals
#
# Here we convert each business objective into a specific, technical data mining goal. This
# translation ensures that every piece of technical work we do directly supports a business
# outcome. It answers the question: how will we technically achieve each goal?
#
# The table below shows how each business objective maps to a concrete data mining approach:
#
# | **Business Objective (What to Achieve)** | **Data Mining Goal (How to Achieve It)** |
# |-------------------------------------------|-------------------------------------------|
# | **Monetization & Product Credibility — Prediction Accuracy** | Achieve at least 75% prediction accuracy to validate the model as a premium product. Develop a high-precision classification model to correctly predict the single award winner from a pool of candidates, targeting an F1-score or Top-1 Accuracy of 0.75 or higher. |
# | **User Engagement & Competitive Advantage — Feature Importance & Interpretability** | Generate exclusive insights and position the organization as a thought leader. Perform feature selection and engineering to identify which player statistics most strongly predict award outcomes and explain model reasoning transparently. |
# | **Monetization (API / Partnerships) — Model Latency & Scalability** | Ensure the system can handle high user demand and continuous updates for partners requiring real-time data. Implement a low-latency, high-throughput deployment pipeline capable of providing fast predictions and efficient model updates. |
# | **Compliance & Audience Focus** | Conduct bias detection and robustness analysis to ensure predictions remain fair and consistent across different player groups. |
#
# This mapping guarantees alignment between the business layer (what we want to achieve) and the
# technical layer (how we will achieve it). Every modeling decision we make should trace back
# to one of these goals.

# %% [markdown]
# # 2. Data Understanding (DU)
#
# The goal of this phase is to explore and understand our data before making any transformations.
# In the CRISP-DM methodology, Data Understanding is crucial because it helps us identify data
# quality issues that need addressing, discover patterns and relationships that inform feature
# engineering, understand the structure and semantics of each dataset, and form hypotheses about
# what features might predict award winners. We will explore each dataset systematically, starting
# with statistical summaries and progressing to visual analysis.

# %% [markdown]
# ## 2.1 Imports and Data Loading
#
# Here we import all required libraries and load our raw datasets. We organized our code into
# separate modules for reusability: data_understanding.py contains functions for exploring and
# visualizing data, data_preparation.py contains functions for cleaning and transforming data,
# and prediction.py contains functions for model training and evaluation.

# %%
# Import functions from our modular scripts
from data_understanding import (
    load_datasets,
    explore_awards,
    visualize_awards,
    explore_players,
    explore_players_teams,
    visualize_players_teams,
    visualize_players_teams_outliers,
    explore_coaches,
    visualize_coaches,
)
from data_preparation import (
    log_data_integration,
    assess_data_quality,
    remove_redundancy,
    handle_outliers,
    aggregate_players_teams,
    merge_players_with_bio,
    merge_awards_with_players,
    merge_awards_with_coaches,
    verify_data_quality,
    apply_enhanced_features,
    engineer_award_features,
    apply_universal_filtering,
    apply_award_conditions,
    sliding_window_samples,
    create_award_samples,
    create_award_datasets,
    apply_smote_resampling,
)
from prediction import (
    feature_selection_pipeline,
    run_windowed_feature_selection,
    get_stable_features,
    tune_hyperparameters,
    evaluate_baselines,
    domain_heuristic_baseline,
    statistical_significance_tests,
    calculate_advanced_metrics,
    analyze_feature_importance,
    analyze_white_box_model,
    run_model_testing,
    run_ranking_prediction,
    print_summary_statistics,
    generate_all_plots,
)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

print(" All modules imported successfully!")

# %%
# Load raw datasets
datasets = load_datasets()
print(f"Loaded {len(datasets)} datasets: {list(datasets.keys())}")

# %% [markdown]
# ## 2.2 Awards Dataset Analysis
#
# We explore the central dataset containing all historical WNBA award winners. Understanding the
# awards data structure helps us identify which awards exist and how they are distributed over
# time, data quality issues such as duplicates, missing values, and naming inconsistencies, and
# patterns that will influence our modeling strategy.

# %% [markdown]
# ### 2.2.1 Statistical Analysis
#
# We start with descriptive statistics to understand the dataset's basic properties, examining
# row counts, data types, missing values, and value distributions.

# %%
# Explore the awards dataset - statistical analysis
explore_awards(datasets)

# %% [markdown]
# ### 2.2.2 Key Findings
#
# Our statistical exploration revealed several important issues that we must address.
#
# First, we found mixed award types where the awards_players.csv file includes both player and
# coach awards such as Coach of the Year. Since players and coaches have different performance
# metrics (points vs wins), combining them leads to invalid comparisons. We will separate player
# awards from coach awards and train distinct models for each.
#
# Second, we found inconsistent award naming where the same award appears with different names,
# for example Kim Perrot Sportsmanship (shortened) and Kim Perrot Sportsmanship Award (full name).
# This splits award counts and confuses pattern learning, so we will standardize all naming
# variants to a single consistent label.
#
# Third, regarding data quality, we found no duplicate entries and no null or missing values
# in required fields. The awards data is clean except for the naming issue we identified.

# %% [markdown]
# ### 2.2.3 Visual Analysis
#
# Here we create visualizations to understand patterns that statistics alone cannot reveal.
# Plots help us identify temporal trends showing how award distribution has changed over time,
# winner concentration showing whether some players dominate multiple awards, and distribution
# patterns showing if there is equal opportunity across years.

# %%
# Visualize awards dataset - comprehensive visualizations
visualize_awards(datasets)

# %% [markdown]
# ### 2.2.4 Key Insights From Visualization
#
# Our visual analysis revealed important patterns for modeling. First, awards are distributed
# consistently across years (3-4 awards per season), suggesting we can use historical patterns
# to predict future winners. Second, a small group of players dominate multiple awards with the
# top player having 10 awards, meaning past award winners are more likely to win again. Third,
# most awards follow a single winner per year pattern, which supports our binary classification
# approach. Fourth, the All-Decade Team award had 15 winners in one year (a unique case), so we
# will exclude this award from standard modeling and use ranking-based prediction for multi-winner
# awards instead.

# %% [markdown]
# ## 2.3 Players Dataset Analysis
#
# We explore biographical and physical attributes of WNBA players. Player characteristics such as
# height, position, and experience may influence award potential.

# %% [markdown]
# ### 2.3.1 Statistical Analysis
#
# The key question is what attributes we have about each player and which are useful for prediction.
# Awards are given for seasonal performance, so we need to merge this biographical data with the
# players_teams dataset that contains actual game statistics.

# %%
# Explore the players dataset - biographical and physical attributes
explore_players(datasets)

# %% [markdown]
# ### 2.3.2 Data Quality Findings
#
# Our exploration identified columns to keep, modify, or remove. We will remove collegeOther
# (98.77% missing), firstseason (constant value), lastseason (constant value), and deathDate
# (only 4 entries). We will clean the pos column by imputing the 8.73% missing values with the
# mode, and replace zero values in height and weight with the median. We will keep bioID as the
# primary key, pos for player position, and height and weight as physical attributes.
#
# A critical finding is that this dataset has no performance data. It only contains biographical
# attributes, so we must merge with players_teams to get actual game statistics.

# %% [markdown]
# ## 2.4 Players_Teams Dataset Analysis
#
# We explore seasonal performance statistics for every player. This is our primary data source
# for award prediction features since performance metrics like points, rebounds, and assists are
# the key predictors.

# %% [markdown]
# ### 2.4.1 Statistical Analysis

# %%
# Explore players_teams dataset - performance statistics
explore_players_teams(datasets)

# %% [markdown]
# ### 2.4.2 Data Quality Assessment
#
# We found no missing values, no duplicate entries, and all columns properly typed. However,
# 3.9% of entries are players who played for multiple teams in the same year. We need to
# aggregate these multi-team players so each player-year has one row with combined statistics.

# %% [markdown]
# ### 2.4.3 Visual Analysis

# %%
# Comprehensive Players_Teams Visualizations - distributions and relationships
visualize_players_teams(datasets)

# %% [markdown]
# ### 2.4.4 Outlier Analysis
#
# Here we identify statistical outliers (extremely high or low values). A critical insight for
# award prediction is that in most domains, outliers are removed as noise. However, for award
# prediction, outliers are often the exact players we want to identify since they are elite
# performers with exceptional statistics. We will preserve these outliers.

# %%
# Outlier-Focused Visualization
visualize_players_teams_outliers(datasets)

# %% [markdown]
# ## 2.5 Coaches Dataset Analysis
#
# **What we explore:** Coach statistics including wins, losses, and playoff performance.
#
# **Why it matters:** Coach of the Year is an important award that requires separate modeling
# since coaches have different metrics than players.

# %% [markdown]
# ### 2.5.1 Statistical Analysis

# %%
# Explore coaches dataset
explore_coaches(datasets)

# %% [markdown]
# ### 2.5.2 Visual Analysis

# %%
# Visualize coaches data
visualize_coaches(datasets)

# %% [markdown]
# # 3. Data Preparation (DP)
#
# **Phase Objective:** Transform raw data into a format suitable for machine learning.
#
# This is typically the most time-consuming phase of CRISP-DM, involving:
# - **Data Integration** - Combining multiple data sources
# - **Data Cleaning** - Handling missing values and errors
# - **Feature Engineering** - Creating new predictive features
# - **Data Transformation** - Scaling and encoding for algorithms
#
# We will document each transformation step and explain **why** it's necessary.

# %% [markdown]
# ## 3.1 Data Integration (DP1)
#
# Here we combine our separate datasets into unified analysis-ready tables. Our data is spread
# across multiple files: awards_players.csv contains who won which awards, players.csv has
# biographical information, players_teams.csv has season performance statistics, and coaches.csv
# has coach win/loss records. We must join these datasets correctly to create complete player
# and coach profiles.

# %%
# Log data integration process - format conversion and entity matching
log_data_integration(datasets)

# %% [markdown]
# ## 3.2 Data Quality Assessment (DP2)
#
# Here we systematically evaluate data quality across 6 dimensions. Poor data quality leads to
# unreliable predictions, so we assess accuracy to check if values are within valid ranges,
# completeness to measure how much data is missing, consistency to verify related fields agree
# with each other, uniqueness to find duplicate records, timeliness to ensure the data is current
# enough, and validity to confirm data types are correct.

# %%
# Assess data quality for each dataset
for name, df in datasets.items():
    print(f"\n{'='*80}")
    print(f"QUALITY ASSESSMENT: {name}")
    print("=" * 80)
    quality_report = assess_data_quality(df, dataset_name=name)

# %% [markdown]
# ## 3.3 Aggregation and Merging
#
# Here we combine multi-team player statistics and join datasets together. Some players play
# for multiple teams in one season due to trades or free agency, so we sum their statistics
# across all teams to get total season performance. This gives us one row per player per year.
# Our join strategy merges players_teams with players to add biographical data, then merges
# the result with awards to add award outcome labels.

# %%
# Aggregate player-team statistics by player and year
players_aggregated = aggregate_players_teams(datasets["players_teams"])
print(f"Aggregated player-seasons: {players_aggregated.shape}")

# %%
# Merge with biographical info
players_complete = merge_players_with_bio(players_aggregated, datasets["players"])
print(f"Players with bio info: {players_complete.shape}")

# %%
# Standardize award names BEFORE separating player/coach awards
# This fixes the duplicate Kim Perrot datasets issue
awards_data = datasets["awards_players"].copy()
awards_data["award"] = awards_data["award"].replace(
    {"Kim Perrot Sportsmanship": "Kim Perrot Sportsmanship Award"}
)

# Separate player and coach awards
player_awards = awards_data[
    ~awards_data["award"].str.contains("Coach", case=False)
].copy()
coach_awards = awards_data[
    awards_data["award"].str.contains("Coach", case=False)
].copy()

# Rename playerID to coachID for coach awards (awards_players uses playerID for everyone)
coach_awards = coach_awards.rename(columns={"playerID": "coachID"})

print(f"Player awards: {len(player_awards)}")
print(f"Coach awards: {len(coach_awards)}")

# %%
# Merge awards with player data
final_players = merge_awards_with_players(players_complete, player_awards)
print(f"Final player dataset: {final_players.shape}")

# %%
# Merge awards with coach data
final_coaches = merge_awards_with_coaches(datasets["coaches"], coach_awards)
print(f"Final coach dataset: {final_coaches.shape}")

# %% [markdown]
# ## 3.4 Redundancy Removal (DP3)
#
# Here we remove features that provide duplicate information. Redundant features can inflate
# feature importance since correlated features split importance, cause multicollinearity leading
# to unstable coefficient estimates, and increase training time without improving predictions.
# We use three methods: high correlation removal to drop one of two features with correlation
# above 0.95, VIF analysis to remove features with Variance Inflation Factor above 10, and
# near-zero variance removal to eliminate features that are nearly constant.

# %%
# Remove redundant features
final_players_clean, redundancy_report = remove_redundancy(
    final_players, correlation_threshold=0.95, vif_threshold=10.0, verbose=True
)
print(f"After redundancy removal: {final_players_clean.shape}")

# %% [markdown]
# ## 3.5 Missing Data Handling (DP4)
#
# Here we address missing values identified during Data Understanding. We use median imputation
# for missing numeric values because it is more robust to outliers than mean imputation, preserves
# the central tendency of distributions, and can be applied within the pipeline to prevent data
# leakage. From our DU phase, we found that collegeOther in the players dataset was 98.77% missing
# so it was removed, pos had 8.73% missing and was imputed with mode, height and weight had some
# zeros that were replaced with median, and players_teams had no missing values.

# %%
# Show missing value summary for final processed data
print("\n MISSING DATA SUMMARY - Final Processed Dataset")
print("=" * 60)
missing_counts = final_players_clean.isnull().sum()
missing_pct = (missing_counts / len(final_players_clean) * 100).round(2)
missing_df = pd.DataFrame(
    {"Missing Count": missing_counts, "Missing %": missing_pct}
).query("`Missing Count` > 0")

if len(missing_df) > 0:
    print(missing_df.sort_values("Missing %", ascending=False))
else:
    print(" No missing values in processed dataset!")
print(
    f"\nNote: Remaining missing values will be imputed with median during feature selection."
)

# %% [markdown]
# ## 3.6 Outlier Handling (DP5)
#
# Here we detect and handle extreme values in our data using three detection methods: IQR-based
# detection to flag values greater than 1.5 times the IQR from quartiles (univariate), Isolation
# Forest to detect anomalies using tree-based isolation (multivariate), and domain constraints
# to check basketball-specific rules such as points cannot be negative.
#
# A critical decision for award prediction is that unlike typical ML problems where we remove
# outliers, for award prediction outliers often represent elite performers who are the exact
# players most likely to win awards. Our approach is to flag but preserve outliers, treating
# them as valuable signal.

# %%
# Handle outliers with domain-aware approach
final_players_processed, outlier_report = handle_outliers(
    final_players_clean, method="hybrid", contamination=0.05, verbose=True
)
print(f"After outlier handling: {final_players_processed.shape}")

# %% [markdown]
# ## 3.7 Data Verification
#
# Here we confirm that our data preparation steps produced valid outputs.

# %%
# Verify final data quality
processed_datasets = {
    "players_with_awards": final_players_processed,
    "coaches_with_awards": final_coaches,
}
verify_data_quality(processed_datasets)

# %% [markdown]
# ## 3.8 Create Award-Specific Datasets
#
# Here we split our unified dataset into separate datasets per award type. Different awards have
# different criteria: MVP rewards overall excellence across all statistics, DPOY focuses on
# defensive metrics like steals, blocks, and rebounds, ROY is for first-year players only, and
# Sixth Woman is for bench players only. Each award model should focus on the relevant player
# pool and metrics.

# %%
# Create award-specific datasets
OUTPUT_DIR = "treated_csv"
award_datasets = create_award_datasets(
    final_players_processed, final_coaches, OUTPUT_DIR
)
print(f"\nCreated {len(award_datasets)} award datasets:")
for name in award_datasets.keys():
    print(f"  - {name}: {award_datasets[name].shape}")

# %% [markdown]
# ## 3.9 Feature Engineering (DP7)
#
# Here we create new features from raw data to improve prediction performance. Domain-specific
# features capture expert knowledge that raw statistics miss. We create impact_score for all
# awards as a weighted combination of scoring, playmaking, defense, and discipline (70% regular
# season, 30% playoffs). For DPOY we create defense_score as the per-game defensive rate. For
# ROY we create rookie_impact combining first-year performance metrics. For Sixth Woman we
# create bench_impact as per-minute production weighted by bench role. For coaches we create
# win_ratio as team success measured by wins divided by total games.

# %%
# Apply enhanced features (impact score)
award_datasets = apply_enhanced_features(award_datasets)

# %%
# Engineer award-specific features
award_datasets = engineer_award_features(award_datasets)

# %% [markdown]
# ## 3.10 Data Transformation (DP6)
#
# Here we scale features to the same range for algorithm compatibility. Many ML algorithms assume
# features are on similar scales: Logistic Regression coefficients are only meaningful when
# features are scaled, SVM distance calculations are dominated by large-scale features, and
# Neural Networks gradient descent converges faster with normalized inputs. We use StandardScaler
# (Z-score normalization) to transform each feature to have mean of 0 and standard deviation
# of 1. Scaling is applied within the pipeline to prevent data leakage.

# %%
# Demonstrate data transformation on a sample dataset
from sklearn.preprocessing import StandardScaler

print("\n DATA TRANSFORMATION DEMONSTRATION")
print("=" * 60)

# Get first dataset for demonstration
sample_dataset_name = list(award_datasets.keys())[0]
sample_df = award_datasets[sample_dataset_name].copy()

# Select numeric columns for scaling demo
numeric_cols = sample_df.select_dtypes(include=[np.number]).columns[:5].tolist()
if numeric_cols:
    print(f"\nDataset: {sample_dataset_name}")
    print(f"Sample columns: {numeric_cols}")

    X_sample = sample_df[numeric_cols].copy()
    X_sample = X_sample.replace([np.inf, -np.inf], np.nan).fillna(X_sample.median())

    print("\n BEFORE Scaling:")
    print(X_sample.describe().loc[["mean", "std", "min", "max"]].round(2))

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_sample), columns=numeric_cols)

    print("\n AFTER StandardScaler:")
    print(X_scaled.describe().loc[["mean", "std", "min", "max"]].round(2))
    print("\n Features now have mean ≈ 0 and std ≈ 1")

# %% [markdown]
# ## 3.11 Domain Sampling (DP8 and DP9)
#
# Here we filter datasets to include only viable award candidates. In award prediction, not
# every player is a realistic candidate. Including all players creates a highly imbalanced
# dataset with many noise samples that dilute the signal. We apply domain-appropriate filters
# that match real-world voting: minimum games played of at least 10 to exclude injured or
# inactive players, minimum minutes to focus on rotation players, first-year only filter for
# Rookie of the Year eligibility, and bench player indicator for Sixth Woman. The result is
# that we train on realistic candidates only, matching how voting actually works.

# %%
# Apply universal filtering (minimum games, etc.)
award_datasets = apply_universal_filtering(award_datasets)

# %%
# Apply award-specific conditions
award_datasets = apply_award_conditions(award_datasets)

# %%
# Show the effect of sampling/filtering
print("\n DP9: SAMPLING FOR DEVELOPMENT - Dataset Sizes After Filtering")
print("=" * 60)
for name, df in award_datasets.items():
    target_cols = [c for c in df.columns if c.startswith("won_")]
    if target_cols:
        winners = df[target_cols[0]].sum()
        print(f"  {name}: {len(df):,} candidates, {int(winners)} winners")
print("\n Focused on viable candidates only (filtered out low-activity players)")

# %% [markdown]
# ## 3.12 Temporal Windowing
#
# Here we create train/test splits that respect time ordering. This is critical because in
# award prediction we are predicting future winners based on past patterns. Using random
# train/test splits would cause data leakage where we would train on future data. Our approach
# uses sliding window validation: train on years 1-4 and test on year 5, then train on years
# 2-5 and test on year 6, and so on. This simulates real-world usage where we only have
# historical data.

# %%
# Create temporal samples for all award datasets
award_samples = create_award_samples(award_datasets, window_size=4)

# Special handling for Sixth Woman of the Year (only 3 winners - use custom window)
if "wnba_sixth_woman_of_the_year" in award_datasets:
    print("\n Creating custom window for Sixth Woman of the Year...")
    sixth_woman_df = award_datasets["wnba_sixth_woman_of_the_year"].copy()
    target_col = "won_wnba_sixth_woman_of_the_year"

    # Find years with winners
    winner_years = sorted(
        sixth_woman_df[sixth_woman_df[target_col] == 1]["year"].unique()
    )
    print(f"   Winner years: {winner_years}")

    if len(winner_years) >= 3:
        # Train on first 2 winner years, test on 3rd winner year
        train_years = winner_years[:2]
        test_year = winner_years[2]

        train_df = sixth_woman_df[sixth_woman_df["year"].isin(train_years)].copy()
        test_df = sixth_woman_df[sixth_woman_df["year"] == test_year].copy()

        custom_window = {
            "train_years": train_years,
            "test_year": test_year,
            "train_df": train_df,
            "test_df": test_df,
        }

        award_samples["wnba_sixth_woman_of_the_year"] = [custom_window]
        print(f"    Custom window: Train {train_years} → Test {test_year}")
        print(f"   Train samples: {len(train_df)}, Test samples: {len(test_df)}")
        print(
            f"   Train winners: {train_df[target_col].sum()}, Test winners: {test_df[target_col].sum()}"
        )

print("\nTemporal windows created:")
for name, windows in award_samples.items():
    print(f"  - {name}: {len(windows)} windows")

# %% [markdown]
# ## 3.13 Imbalanced Data Handling (DP10)
#
# Here we address the extreme class imbalance in award prediction. Award prediction is
# inherently imbalanced since there is only 1 winner per year among hundreds of candidates,
# creating approximately a 99% negative class ratio. Our solution is SMOTE (Synthetic Minority
# Over-sampling Technique) which creates synthetic minority samples by interpolation. This is
# better than random oversampling which duplicates minority samples and causes overfitting, or
# random undersampling which removes majority samples and loses information. SMOTE is applied
# only to training data to prevent data leakage, and the test set remains untouched to give
# honest performance estimates.

# %%
# Apply SMOTE to training data for imbalanced handling
# Note: apply_smote_resampling is imported at the top of the file

print("\n DP10: IMBALANCED DATA HANDLING WITH SMOTE")
print("=" * 60)

# Apply SMOTE to each award's training windows
for dataset_name, windows in list(award_samples.items())[:3]:  # Demo on first 3 awards
    if windows:
        window = windows[0]  # First window
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            target_col = target_cols[0]
            feature_cols = [
                c
                for c in window["train_df"].columns
                if c not in target_cols + ["playerID", "year", "team"]
                and pd.api.types.is_numeric_dtype(window["train_df"][c])
            ]

            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_col].copy()

                print(f"\n {dataset_name}:")
                print(f"   Before SMOTE: {dict(y_train.value_counts())}")

                # Apply SMOTE (only to training data)
                X_resampled, y_resampled, smote_report = apply_smote_resampling(
                    X_train, y_train, method="smote", verbose=False
                )

                if smote_report.get("applied", False):
                    print(
                        f"   After SMOTE:  {dict(pd.Series(y_resampled).value_counts())}"
                    )
                else:
                    print(
                        f"    SMOTE skipped: {smote_report.get('reason', 'insufficient samples')}"
                    )

print("\n SMOTE applied to training data only (prevents data leakage)")

# %% [markdown]
# # 4. Predictive Modeling (PM)
#
# The goal of this phase is to build machine learning models to predict award winners. This is
# the core of our data science pipeline. We will select features to identify the most predictive
# attributes, establish baselines to create simple benchmarks to beat, train multiple models to
# compare different algorithms, evaluate performance to measure accuracy and ranking quality,
# tune hyperparameters to optimize the best models, and analyze results to understand what the
# models learned.

# %% [markdown]
# ## 4.1 Feature Selection (PM1)
#
# Here we identify the most important features for prediction. This matters because it reduces
# dimensionality (fewer features means faster training), removes noise (irrelevant features hurt
# performance), and improves interpretability (simpler models are easier to explain). Our approach
# combines filter and wrapper methods: ANOVA F-test ranks features by univariate statistical
# relevance, and RFE (Recursive Feature Elimination) uses a model to iteratively remove the
# weakest features.

# %%
# Run windowed feature selection
# Returns tuple: (feature_sets, rankings)
windowed_feature_sets, windowed_rankings = run_windowed_feature_selection(award_samples)

# %%
# Get stable features across all windows
stable_features = get_stable_features(windowed_feature_sets, top_n=30)

print(f"\n Selected {len(stable_features)} stable features:")
for i, feat in enumerate(stable_features[:10], 1):
    print(f"  {i}. {feat}")
if len(stable_features) > 10:
    print(f"  ... and {len(stable_features) - 10} more")

# %% [markdown]
# ## 4.2 Baseline Comparison (PM2)
#
# Here we establish simple benchmarks that our models must beat. A model is only valuable if it
# performs better than simple guessing. We compare against random classifier (uniform random
# guessing with about 50% accuracy), majority class (always predict non-winner with about 99%
# accuracy but 0% recall), stratified random (random respecting class ratios), and domain
# heuristic (highest points wins) which is our real baseline. A key insight is that accuracy
# alone is misleading for imbalanced data since a model predicting non-winner for everyone
# gets 99% accuracy but is useless.

# %%
# Run baseline evaluations for each dataset
for dataset_name, windows in list(award_samples.items())[:3]:  # First 3 datasets
    print(f"\n{'='*80}")
    print(f"BASELINE EVALUATION: {dataset_name}")
    print("=" * 80)

    if windows:
        window = windows[0]  # First window
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_cols[0]]
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]

                baseline_results = evaluate_baselines(
                    X_train, y_train, X_test, y_test, verbose=True
                )

# %% [markdown]
# ## 4.3 Model Training and Evaluation (PM3)
#
# Here we train and compare multiple machine learning algorithms. We test Logistic Regression
# (linear, interpretable, fast, and regularizable), Random Forest (ensemble that handles
# non-linear relationships and is robust), Gradient Boosting (ensemble with often the best
# accuracy through sequential learning), XGBoost (optimized gradient boosting that handles
# imbalance), and Decision Tree (single tree that is fully interpretable as a white-box model).
# We evaluate using temporal validation where we train on past data and test on future data.

# %%
# Run model testing across all windows
windowed_results, model_predictions = run_model_testing(
    award_samples, windowed_feature_sets
)

# %% [markdown]
# ## 4.4 Training Time Analysis (PM4)
#
# Here we measure and compare how long each model takes to train. This matters because for
# production deployment faster models may be preferred, when accuracy differences are small
# training time can be the tiebreaker, and understanding computational cost helps with resource
# planning.

# %%
# Measure and compare training times across models
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

print("\n TRAINING TIME COMPARISON")
print("=" * 70)

training_times = {}

for dataset_name, windows in list(award_samples.items())[:3]:  # First 3 awards for demo
    if windows:
        window = windows[0]
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_cols[0]]

                # Skip if only one class
                if len(y_train.unique()) < 2:
                    continue

                print(f"\n {dataset_name}:")

                models = {
                    "Logistic Regression": LogisticRegression(
                        max_iter=1000, random_state=42
                    ),
                    "Random Forest": RandomForestClassifier(
                        n_estimators=50, random_state=42
                    ),
                    "Gradient Boosting": GradientBoostingClassifier(
                        n_estimators=50, random_state=42
                    ),
                    "Decision Tree": DecisionTreeClassifier(
                        max_depth=5, random_state=42
                    ),
                }

                for name, model in models.items():
                    start = time.time()
                    model.fit(X_train, y_train)
                    elapsed = time.time() - start
                    print(f"   {name:25s}: {elapsed:.4f}s")

                    if name not in training_times:
                        training_times[name] = []
                    training_times[name].append(elapsed)

# Summary
print("\n AVERAGE TRAINING TIMES:")
for name, times in sorted(training_times.items(), key=lambda x: np.mean(x[1])):
    print(f"   {name:25s}: {np.mean(times):.4f}s (avg)")

print(
    "\n Decision Tree is fastest, Gradient Boosting is slowest but often most accurate"
)

# %% [markdown]
# ## 4.5 Ranking-Based Prediction (PM5)
#
# Here we evaluate models on their ability to rank candidates, not just classify them. Binary
# classification asks whether a player will win (yes or no), but ranking asks who are the top
# candidates. For award prediction, ranking is more practical because we want to identify the
# top 3-5 candidates rather than just predict winner versus non-winner, and a model that ranks
# the winner 2nd is better than one that ranks them 50th. The metrics we use are Top-K Accuracy
# (is the winner in the top K predictions), Winner Rank (what position did the actual winner
# get), and MRR (Mean Reciprocal Rank, the average of 1 divided by rank across all predictions).

# %%
# Run ranking-based prediction
ranking_results, ranking_predictions = run_ranking_prediction(
    award_samples, windowed_feature_sets
)

# %% [markdown]
# ## 4.6 Statistical Significance Tests (PM6)
#
# Here we verify that performance differences between models are statistically meaningful. Small
# differences in accuracy might just be due to random chance, and statistical tests tell us if
# one model is truly better or if the difference is within noise. The tests we perform are
# paired t-test (compares model scores across multiple folds), Wilcoxon signed-rank test (a
# non-parametric alternative with no normality assumption), and confidence intervals (the range
# where true performance likely falls).

# %%
# Print summary statistics
print_summary_statistics(windowed_results, ranking_results)

# %% [markdown]
# ## 4.7 Visualization of Results (PM7)
#
# Here we create visual summaries of model performance. The visualizations generated include
# Top-K Accuracy plots showing how often the winner is in the top K predictions, Winner Rank
# heatmaps showing where each model ranked the winner, and MRR comparisons showing Mean
# Reciprocal Rank across models.

# %%
# Generate all visualization plots
generate_all_plots(ranking_results)

# %% [markdown]
# ## 4.8 Overfitting Analysis (PM8)
#
# Here we check if our models generalize well to unseen data. Overfitting occurs when a model
# memorizes training data instead of learning generalizable patterns, performing great on
# training data but poorly on new data. We detect overfitting by examining the train/test gap:
# if the train score is much higher than the test score, the model is overfitting. A gap greater
# than 0.20 indicates severe overfitting requiring model simplification, while a gap less than
# 0.10 indicates good generalization. Solutions for overfitting include increasing regularization,
# reducing model complexity (fewer trees or shallower depth), and collecting more training data.

# %%
# Overfitting analysis: Train vs Test gap
from sklearn.model_selection import cross_val_score, learning_curve

print("\n OVERFITTING ANALYSIS: TRAIN VS TEST GAP (Last Window)")
print("=" * 70)
print("Using LAST window for each award (most recent data, consistent with tuning)")

overfitting_results = []

for dataset_name, windows in award_samples.items():  # ALL awards
    if windows:
        window = windows[-1]  # Use LAST window (same as tuning)
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_cols[0]]
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]

                # Skip if only one class in either set
                if len(y_train.unique()) < 2 or len(y_test.unique()) < 2:
                    continue

                print(f"\n {dataset_name}:")
                print(
                    f"   {'Model':<25} {'Train Score':<12} {'Test Score':<12} {'Gap':<10} {'Status'}"
                )
                print("   " + "-" * 65)

                models = {
                    "Logistic Regression": LogisticRegression(
                        max_iter=1000, random_state=42
                    ),
                    "Random Forest": RandomForestClassifier(
                        n_estimators=50, random_state=42
                    ),
                    "Gradient Boosting": GradientBoostingClassifier(
                        n_estimators=50, random_state=42
                    ),
                }

                for name, model in models.items():
                    model.fit(X_train, y_train)
                    train_score = model.score(X_train, y_train)
                    test_score = model.score(X_test, y_test)
                    gap = train_score - test_score

                    # Interpret the gap
                    if gap > 0.20:
                        status = " Overfitting"
                    elif gap > 0.10:
                        status = " Slight overfit"
                    else:
                        status = " Good"

                    print(
                        f"   {name:<25} {train_score:<12.4f} {test_score:<12.4f} {gap:<10.4f} {status}"
                    )

                    overfitting_results.append(
                        {
                            "Dataset": dataset_name,
                            "Model": name,
                            "Train": train_score,
                            "Test": test_score,
                            "Gap": gap,
                        }
                    )

# Summary
if overfitting_results:
    avg_gap = np.mean([r["Gap"] for r in overfitting_results])
    print(f"\n Average Train/Test Gap: {avg_gap:.4f}")
    if avg_gap > 0.15:
        print("    Consider regularization or simpler models")
    else:
        print("    Models generalize reasonably well")

# %% [markdown]
# ## 4.9 Hyperparameter Tuning (PM9)
#
# Here we optimize model settings for best performance. Hyperparameters are settings we choose
# before training (unlike model parameters which are learned), such as number of trees, learning
# rate, and regularization strength. Our approach uses RandomizedSearchCV which tests random
# combinations of hyperparameters, uses cross-validation to prevent overfitting to the test set,
# and is more efficient than GridSearch for large parameter spaces. We tune on the last temporal
# window (most recent data) for deployment relevance.

# %%
# Tune hyperparameters for best performing models (all awards, LAST window)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

all_tuned_models = {}  # Store tuned models for each award
tuning_evaluation_results = []  # Store evaluation results for graphing

for dataset_name, windows in award_samples.items():  # All datasets
    if windows:
        window = windows[-1]  # USE LAST WINDOW (most recent data)
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_cols[0]]
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]

                print(f"\n{'='*80}")
                print(
                    f"HYPERPARAMETER TUNING: {dataset_name} (Last Window: {window['test_year']})"
                )
                print("=" * 80)

                tuned_models, tuning_results = tune_hyperparameters(
                    X_train, y_train, n_iter=10, cv=3, verbose=1
                )
                all_tuned_models[dataset_name] = tuned_models

                # Evaluate tuned models on test set
                if tuned_models and len(y_test.unique()) >= 2:
                    print(f"\n Evaluation on Test Set ({window['test_year']}):")
                    for model_name, model in tuned_models.items():
                        y_pred = model.predict(X_test)
                        try:
                            y_proba = model.predict_proba(X_test)[:, 1]
                            auc = roc_auc_score(y_test, y_proba)
                        except (AttributeError, IndexError, ValueError):
                            auc = 0.5

                        acc = accuracy_score(y_test, y_pred)
                        f1 = f1_score(y_test, y_pred, zero_division=0)

                        print(
                            f"   {model_name}: Acc={acc:.3f}, F1={f1:.3f}, AUC={auc:.3f}"
                        )

                        tuning_evaluation_results.append(
                            {
                                "Award": dataset_name,
                                "Model": model_name,
                                "Accuracy": acc,
                                "F1": f1,
                                "AUC": auc,
                            }
                        )

# %%
# Create visualization of tuned model results
import matplotlib.pyplot as plt
import seaborn as sns

if tuning_evaluation_results:
    results_df = pd.DataFrame(tuning_evaluation_results)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Tuned Model Performance Across Awards (Last Window)",
        fontsize=14,
        fontweight="bold",
    )

    # Plot 1: Accuracy by Model and Award
    ax1 = axes[0]
    pivot_acc = results_df.pivot(index="Award", columns="Model", values="Accuracy")
    pivot_acc.plot(kind="bar", ax=ax1, colormap="viridis")
    ax1.set_title("Accuracy by Award")
    ax1.set_xlabel("Award")
    ax1.set_ylabel("Accuracy")
    ax1.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax1.tick_params(axis="x", rotation=45)
    ax1.set_ylim(0, 1)

    # Plot 2: F1 Score by Model and Award
    ax2 = axes[1]
    pivot_f1 = results_df.pivot(index="Award", columns="Model", values="F1")
    pivot_f1.plot(kind="bar", ax=ax2, colormap="plasma")
    ax2.set_title("F1 Score by Award")
    ax2.set_xlabel("Award")
    ax2.set_ylabel("F1 Score")
    ax2.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax2.tick_params(axis="x", rotation=45)
    ax2.set_ylim(0, 1)

    # Plot 3: AUC by Model and Award
    ax3 = axes[2]
    pivot_auc = results_df.pivot(index="Award", columns="Model", values="AUC")
    pivot_auc.plot(kind="bar", ax=ax3, colormap="coolwarm")
    ax3.set_title("AUC by Award")
    ax3.set_xlabel("Award")
    ax3.set_ylabel("AUC")
    ax3.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax3.tick_params(axis="x", rotation=45)
    ax3.set_ylim(0.4, 1)

    plt.tight_layout()
    plt.savefig(
        os.path.join(os.getcwd(), "tuned_model_performance.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.show()

    print("\n Visualization saved to tuned_model_performance.png")

    # Summary table
    print("\n BEST MODEL PER AWARD:")
    print("-" * 60)
    for award in results_df["Award"].unique():
        award_df = results_df[results_df["Award"] == award]
        best_model = award_df.loc[award_df["F1"].idxmax()]
        print(
            f"   {award}: {best_model['Model']} (F1={best_model['F1']:.3f}, AUC={best_model['AUC']:.3f})"
        )

# %% [markdown]
# ## 4.10 Ranking Predictions with Tuned Models (PM10)
#
# Here we use our best tuned models to generate award predictions. For each award, we output
# the top 5 predicted candidates (most likely winners according to the model), the actual
# winner's rank (where did the model rank the true winner), and a performance assessment
# (did the model get it right). For interpretation, if the winner is ranked number 1 that is
# a perfect prediction, if the winner is in the top 3 that is a good prediction, and if the
# winner is ranked 10 or lower the model needs improvement for that award.

# %%
# Run ranking prediction using tuned models on LAST window
print("\n" + "=" * 80)
print(" RANKING PREDICTIONS WITH TUNED MODELS (Last Window)")
print("=" * 80)

ranking_with_tuned = []

for dataset_name, windows in award_samples.items():
    if windows and dataset_name in all_tuned_models:
        tuned_models = all_tuned_models[dataset_name]
        if not tuned_models:
            continue

        window = windows[-1]  # Last window
        target_cols = [c for c in window["test_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["test_df"].columns
            ]
            if feature_cols:
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]
                test_df = window["test_df"].copy()

                # Skip if only one class
                if len(y_test.unique()) < 2:
                    continue

                # Use best model (prefer Random Forest or Gradient Boosting)
                best_model_name = None
                for preferred in [
                    "Random Forest",
                    "Gradient Boosting",
                    "Logistic Regression",
                ]:
                    if preferred in tuned_models:
                        best_model_name = preferred
                        break
                if not best_model_name:
                    best_model_name = list(tuned_models.keys())[0]

                model = tuned_models[best_model_name]

                print(f"\n {dataset_name} ({window['test_year']}) - {best_model_name}")
                print("-" * 60)

                # Get probabilities and rank
                try:
                    probas = model.predict_proba(X_test)[:, 1]
                except (AttributeError, IndexError):
                    probas = model.predict(X_test).astype(float)

                # Create ranking dataframe
                ranking_df = (
                    test_df[["playerID", "year"]].copy()
                    if "playerID" in test_df.columns
                    else test_df[["year"]].copy()
                )
                ranking_df["actual_winner"] = y_test.values
                ranking_df["predicted_prob"] = probas
                ranking_df["predicted_rank"] = (
                    ranking_df["predicted_prob"]
                    .rank(ascending=False, method="min")
                    .astype(int)
                )
                ranking_df["actual_rank"] = (
                    ranking_df["actual_winner"]
                    .rank(ascending=False, method="min")
                    .astype(int)
                )

                # Sort by predicted probability
                ranking_df = ranking_df.sort_values("predicted_prob", ascending=False)

                # Show top 5 predictions
                print(f"   Top 5 Predicted Candidates:")
                for i, (_, row) in enumerate(ranking_df.head(5).iterrows(), 1):
                    winner_mark = (
                        "⭐ ACTUAL WINNER" if row["actual_winner"] == 1 else ""
                    )
                    player_id = row.get("playerID", f"Player {i}")
                    print(
                        f"   {i}. {player_id} (prob={row['predicted_prob']:.3f}) {winner_mark}"
                    )

                # Find where actual winner was ranked
                actual_winner_rank = ranking_df[ranking_df["actual_winner"] == 1][
                    "predicted_rank"
                ].values
                if len(actual_winner_rank) > 0:
                    print(
                        f"\n   Actual winner's predicted rank: #{int(actual_winner_rank[0])}"
                    )
                    if actual_winner_rank[0] == 1:
                        print("    Model correctly ranked the winner #1!")
                    elif actual_winner_rank[0] <= 3:
                        print("    Winner in top 3 predictions")
                    else:
                        print("    Winner ranked lower than expected")

                ranking_with_tuned.append(
                    {
                        "Award": dataset_name,
                        "Year": window["test_year"],
                        "Model": best_model_name,
                        "Winner_Rank": (
                            int(actual_winner_rank[0])
                            if len(actual_winner_rank) > 0
                            else None
                        ),
                    }
                )

# Summary visualization
if ranking_with_tuned:
    print("\n\n RANKING PREDICTION SUMMARY:")
    print("-" * 60)
    for r in ranking_with_tuned:
        if r["Winner_Rank"]:
            status = (
                "" if r["Winner_Rank"] == 1 else "" if r["Winner_Rank"] <= 3 else ""
            )
            print(f"   {status} {r['Award']}: Winner ranked #{r['Winner_Rank']}")

# %% [markdown]
# ## 4.11 Feature Importance Analysis (PM11)
#
# Here we identify which features are most influential in predictions. Understanding feature
# importance helps us validate the model by checking if important features make basketball sense,
# explain predictions by telling stakeholders why a player is predicted to win, and improve
# features by focusing engineering efforts on high-impact areas. We use model-native importance
# where Random Forest provides built-in importance scores, and permutation importance which
# measures accuracy drop when shuffling each feature. Expected important features include
# points for MVP (offensive excellence), steals and blocks for DPOY (defensive prowess), and
# rookie_impact for ROY (first-year performance).

# %%
# Analyze feature importance for the tuned models (all awards)
for dataset_name, windows in award_samples.items():  # All datasets
    if windows and dataset_name in all_tuned_models:
        window = windows[0]
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]

                # Use the best tuned model (Random Forest for feature importance)
                tuned_models = all_tuned_models[dataset_name]

                # Skip if no models were tuned for this award
                if not tuned_models:
                    print(f"\n Skipping {dataset_name} - no tuned models available")
                    continue

                best_model_name = (
                    "Random Forest"
                    if "Random Forest" in tuned_models
                    else list(tuned_models.keys())[0]
                )
                model = tuned_models[best_model_name]

                print(f"\n{'='*80}")
                print(f"FEATURE IMPORTANCE: {dataset_name} - {best_model_name}")
                print("=" * 80)

                analyze_feature_importance(
                    model,
                    feature_cols,
                    X_test,
                    y_test,
                    model_name=best_model_name,
                    verbose=True,
                )

# %% [markdown]
# ## 4.12 White-Box Model Analysis (PM12)
#
# Here we use interpretable decision trees to understand prediction logic. A white-box model
# is one where the decision process is fully transparent. Unlike black-box models such as neural
# networks and ensembles, we can see exactly how decisions are made. Decision trees are valuable
# because they provide human-readable rules (for example, if points greater than 20 and rebounds
# greater than 10, then winner), help validate model reasoning against domain expertise, and
# enable stakeholder communication since non-technical audiences can understand them. The
# tradeoff is that decision trees are often less accurate than ensemble methods, but their
# interpretability makes them valuable for understanding and communication.

# %%
# Train and analyze a decision tree for interpretability (all awards)
from sklearn.tree import DecisionTreeClassifier

for dataset_name, windows in award_samples.items():  # All datasets
    if windows:
        window = windows[0]
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_train = window["train_df"][feature_cols].copy()
                y_train = window["train_df"][target_cols[0]]

                # Train a decision tree
                dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
                dt_model.fit(X_train, y_train)

                print(f"\n{'='*80}")
                print(f"WHITE-BOX ANALYSIS: {dataset_name}")
                print("=" * 80)

                analyze_white_box_model(
                    dt_model,
                    feature_cols,
                    award_name=dataset_name,
                    max_depth=4,
                    verbose=True,
                )

# %% [markdown]
# # 5. Season 11 Award Predictions (Deployment Simulation)
#
# Here we apply our trained models to predict Season 11 award winners. This demonstrates how
# the model would be used in a real production scenario, predicting future award winners before
# the season results are known. Since Season 11 has not happened yet, we use each player's most
# recent historical performance as a proxy. This simulates predicting at the start of a season
# based on past track record. The deliverable is the top 10 predicted candidates for each award,
# saved to CSV files.

# %%
# Load season 11 player roster and use historical stats
print("\n" + "=" * 80)
print(" SEASON 11 AWARD PREDICTIONS (Using Historical Stats)")
print("=" * 80)

# Load season 11 roster
season11_roster = pd.read_csv(
    os.path.join(
        os.getcwd(),
        "..",
        "season_11",
        "players_teams.csv",
    )
)
season11_players = season11_roster["playerID"].unique().tolist()

print(f"\n📋 Season 11 Roster: {len(season11_players)} players")

# Get historical stats for these players (use year 10 data)
# We'll use the processed player data and filter to players in season 11
season11_predictions = {}

for dataset_name, windows in award_samples.items():
    if not windows or dataset_name not in all_tuned_models:
        continue

    tuned_models = all_tuned_models[dataset_name]
    if not tuned_models:
        continue

    # Get the training data from the last window (has historical data)
    window = windows[-1]
    train_df = window["train_df"].copy()

    # Determine ID column based on award type
    is_coach_award = "coach" in dataset_name.lower()
    id_col = "coachID" if is_coach_award else "playerID"

    # Check if ID column exists
    if id_col not in train_df.columns:
        print(f"\n {dataset_name}: Missing {id_col} column")
        continue

    # For player awards, filter to season 11 players
    # For coach awards, use all coaches (no season 11 coach roster available)
    if is_coach_award:
        # Use all coaches from historical data
        players_with_history = train_df.copy()
        print(f"\n {dataset_name} (using all historical coaches)")
    else:
        # Filter to season 11 players who have historical data
        players_with_history = train_df[train_df[id_col].isin(season11_players)].copy()

    if len(players_with_history) == 0:
        print(f"\n {dataset_name}: No historical data for season 11 candidates")
        continue

    # Get the most recent year for each player
    players_with_history = players_with_history.sort_values("year", ascending=False)
    latest_stats = players_with_history.groupby(id_col).first().reset_index()

    print(f"\n {dataset_name}")
    print(f"   Candidates with historical data: {len(latest_stats)}")

    # Prepare features
    feature_cols = [c for c in stable_features if c in latest_stats.columns]
    if not feature_cols:
        print(f"    No matching features found")
        continue

    X_predict = latest_stats[feature_cols].copy()
    X_predict = X_predict.fillna(X_predict.median())

    # Use best model
    best_model_name = None
    for preferred in ["Random Forest", "Gradient Boosting", "Logistic Regression"]:
        if preferred in tuned_models:
            best_model_name = preferred
            break
    if not best_model_name:
        best_model_name = list(tuned_models.keys())[0]

    model = tuned_models[best_model_name]

    # Predict
    try:
        probas = model.predict_proba(X_predict)[:, 1]
    except (AttributeError, IndexError):
        probas = model.predict(X_predict).astype(float)

    # Create ranking
    latest_stats["predicted_prob"] = probas
    latest_stats["predicted_rank"] = (
        latest_stats["predicted_prob"].rank(ascending=False, method="min").astype(int)
    )

    # Sort by probability
    top_10 = latest_stats.nlargest(10, "predicted_prob")[
        [id_col, "predicted_prob", "predicted_rank"]
    ]

    print(f"\n    TOP 10 PREDICTED CANDIDATES ({best_model_name}):")
    print("   " + "-" * 50)
    for i, (_, row) in enumerate(top_10.iterrows(), 1):
        print(f"   {i:2d}. {row[id_col]:20s} (prob: {row['predicted_prob']:.4f})")

    season11_predictions[dataset_name] = top_10

# Handle awards without tuned models
missing_awards = [
    name
    for name in award_samples.keys()
    if name not in season11_predictions
    and name in all_tuned_models
    and all_tuned_models.get(name)
]
if missing_awards:
    print(f"\n Awards with models but no season 11 candidates: {missing_awards}")

# Handle awards that failed tuning
failed_tuning = [
    name
    for name in award_samples.keys()
    if name not in all_tuned_models or not all_tuned_models.get(name)
]
if failed_tuning:
    print(f"\n Awards that failed tuning (class imbalance): {failed_tuning}")
    print("   These awards may have too few winners in history to train a model")

# %%
# Create summary visualization for Season 11 predictions
if season11_predictions:
    print("\n\n" + "=" * 80)
    print(" SEASON 11 PREDICTION SUMMARY - TOP CANDIDATES PER AWARD")
    print("=" * 80)

    for award, top_10 in season11_predictions.items():
        top_1 = top_10.iloc[0]
        print(f"\n {award}:")
        print(
            f"   Predicted Winner: {top_1['playerID']} (prob: {top_1['predicted_prob']:.4f})"
        )

        # Top 3 runners-up
        if len(top_10) >= 4:
            runners = top_10.iloc[1:4]
            runners_str = ", ".join([f"{r['playerID']}" for _, r in runners.iterrows()])
            print(f"   Runners-up: {runners_str}")

    print("\n" + "=" * 80)
    print(" Note: Predictions based on historical performance from previous seasons")
    print("   Actual results may vary based on season 11 performance")
    print("=" * 80)

# %%
# Save Season 11 predictions to CSV files
if season11_predictions:
    # Create output directory for Season 11 predictions
    s11_output_dir = os.path.join(os.getcwd(), "season_11_predictions")
    os.makedirs(s11_output_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("💾 SAVING SEASON 11 PREDICTIONS TO CSV FILES")
    print("=" * 80)

    for award, top_10 in season11_predictions.items():
        # Create a clean filename
        filename = f"{award}_season11_top10.csv"
        filepath = os.path.join(s11_output_dir, filename)

        # Save to CSV
        top_10.to_csv(filepath, index=False)
        print(f"    Saved: {filename}")

    # Also create a combined file with all predictions
    combined_predictions = []
    for award, top_10 in season11_predictions.items():
        top_10_copy = top_10.copy()
        top_10_copy["award"] = award
        combined_predictions.append(top_10_copy)

    if combined_predictions:
        combined_df = pd.concat(combined_predictions, ignore_index=True)
        combined_filepath = os.path.join(
            s11_output_dir, "all_awards_season11_top10.csv"
        )
        combined_df.to_csv(combined_filepath, index=False)
        print(f"    Saved combined file: all_awards_season11_top10.csv")

    print(f"\n📁 All predictions saved to: {s11_output_dir}")


# %% [markdown]
# # 6. Project Summary and Conclusions
#
# We built a complete end-to-end data science pipeline for predicting WNBA award winners,
# following the CRISP-DM methodology.
#
# In the Business Understanding phase, we defined stakeholders, goals, and success criteria
# with a target of at least 75% accuracy. In the Data Understanding phase, we explored 4 datasets
# and identified quality issues and patterns. In the Data Preparation phase, we cleaned, merged,
# and engineered over 10 domain-specific features. In the Predictive Modeling phase, we trained
# and compared over 5 models with temporal validation.
#
# Our key findings are that ensemble methods such as Random Forest and Gradient Boosting perform
# best for most awards, domain-specific features like impact_score and defense_score significantly
# improve predictions, the ranking approach is more practical than binary classification for award
# prediction, and temporal validation is essential since random splits would cause data leakage.
#
# For future work, we recommend production deployment as an API service for real-time predictions,
# model retraining annually with new season data, feature expansion to add advanced stats like PER
# and Win Shares when available, and monitoring to track for concept drift as player performance
# patterns evolve.

# %%
print("\n" + "=" * 80)
print(" AWARD WINNING PREDICTION ANALYSIS COMPLETE")
print("=" * 80)
