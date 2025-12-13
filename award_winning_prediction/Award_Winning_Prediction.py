#!/usr/bin/env python
# coding: utf-8

# %% [markdown]
# # Award Winning Prediction Analysis

# %% [markdown]
# # Business Understanding (BU) ✅

# %% [markdown]
# ## Analysis of requirements with the end user ✅
#
# In modern sports, data analytics plays an increasingly important role in understanding player performance and predicting outcomes. Clubs, analysts, and media outlets rely on data-driven insights to evaluate players objectively.
#
# This project aims to develop a **predictive system** capable of estimating the likelihood of a player winning a specific award (e.g., *Player of the Year*, *Defensive Player of the Year*, *Rookie of the Season*) based on historical and current performance data.
#
# Such a system supports **decision-making**, **media coverage**, and **fan engagement** by providing transparent, data-backed predictions.
# To ensure the system meets the expectations, below are the requirements it should meet depending on the users that we expect to use it:
#
# | **User Type** | **System Requirements / Objectives** |
# |----------------|--------------------------------------|
# | **Sports Analysts / Journalists** | The system must generate accurate and explainable award winner predictions **so that analysts can enhance their articles and forecasts with credible, data-driven insights.** |
# | **Fans / Fantasy Players** | The system must present clear and interactive award predictions **so that fans can follow potential winners and engage more deeply with the award race.** |
# | **Sports Organizations / Scouts** | The system must identify and highlight players most likely to win awards **so that scouts can recognize top-performing talent and emerging stars.** |
# | **Partners (e.g., Betting or Media Platforms)** | The system must provide reliable, real-time award predictions and API access **so that partners can integrate trustworthy insights into their platforms and services.** |

# %% [markdown]
# ## Definition of business goals ✅
#
# Based on the requirements gathered from end users and stakeholders, several key business objectives have been identified to guide the direction of the award prediction system. These objectives define what the system should achieve from both a strategic and operational perspective, ensuring that the final solution not only delivers accurate award predictions but also provides tangible business value to its stakeholders.
#
# The table below summarizes the main business objectives and their respective purposes:
#
# | **Business Objective** | **Description** |
# |--------------------------|-----------------|
# | **Monetization** | Generate revenue by offering award prediction insights as a premium product. This can include paid subscriptions, API licensing, and partnerships with media, fantasy sports, or betting platforms. |
# | **Prediction Accuracy / Product Credibility** | Validate the model as a highly reliable and explainable predictive system. Aim for an award prediction accuracy of **75% or higher** to ensure trust, media adoption, and long-term credibility. |
# | **User Engagement** | Increase engagement with award-related content by providing accessible and interactive predictions. Encourage users to explore rankings, follow candidates, and share insights across platforms. |
# | **Competitive Advantage** | Establish the system as an authoritative and innovative source in **sports award forecasting**, positioning it as a leader in data-driven player performance analysis. |
#
# These objectives ensure that the project delivers value across multiple dimensions — financial sustainability through monetization, technical credibility through accuracy, community growth through engagement, and market differentiation through innovation. Together, they define the strategic foundation for translating business goals into actionable data mining and predictive modeling tasks that align with real-world user needs.

# %% [markdown]
# ## Translation of business goals into data mining goals ✅
#
# Once the key business objectives were defined, the next step was to translate them into specific, measurable **data mining goals**. This ensures that each strategic aim is directly supported by a concrete technical approach, linking business priorities to data-driven implementation.
#
# The following table outlines how each business goal translates into a corresponding data mining goal, describing how the project will achieve measurable results through data analysis and model development:
#
# | **Business Objective (What to Achieve)** | **Data Mining Goal (How to Achieve It)** |
# |-------------------------------------------|-------------------------------------------|
# | **Monetization & Product Credibility — Prediction Accuracy** | Achieve **≥ 75% prediction accuracy** to validate the model as a premium product. Develop a high-precision classification model to correctly predict the single award winner (the "positive" class) from a pool of candidates, targeting an **F1-score** or **Top-1 Accuracy ≥ 0.75**. |
# | **User Engagement & Competitive Advantage — Feature Importance & Interpretability** | Generate exclusive insights and position the organization as a thought leader. Perform feature selection and engineering to identify which player statistics most strongly predict award outcomes and explain model reasoning transparently. |
# | **Monetization (API / Partnerships) — Model Latency & Scalability** | Ensure the system can handle high user demand and continuous updates for partners requiring real-time data. Implement a **low-latency**, **high-throughput** deployment pipeline (e.g., a real-time API) capable of providing fast predictions and efficient model updates. |
# | **Compliance & Audience Focus — Bias Detection & Robustness** | Maintain ethical compliance and tailor outputs to different audiences (e.g., bettors vs. media). Conduct **bias detection** and **robustness analysis** to ensure predictions remain fair and consistent, without favoring specific players or teams. |
#
# This structured mapping guarantees full alignment between the **business layer** (what the project aims to achieve) and the **technical layer** (how those objectives will be realized). By maintaining this alignment, the project ensures that the predictive model not only performs well technically but also delivers tangible strategic value, ethical integrity, and operational scalability.

# %% [markdown]
# # Data Understanding (DU) ✅

# %% [markdown]
# ## Imports and Data Loading ✅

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

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

print("✅ All modules imported successfully!")

# %%
# Load raw datasets
datasets = load_datasets()
print(f"Loaded {len(datasets)} datasets: {list(datasets.keys())}")

# %% [markdown]
# ## Awards Dataset Analysis ✅

# %% [markdown]
# ### Statistical Analysis ✅
#
# We first explore the awards dataset to understand its structure, identify data quality issues, and discover any patterns that will inform our modeling approach.

# %%
# Explore the awards dataset - statistical analysis
explore_awards(datasets)

# %% [markdown]
# ### Key Observations From Statistics ✅
#
# #### 1. Mixed Award Types (Players and Coaches)
#
# The `awards_players.csv` file includes a mix of **player** and **coach** awards, such as *"Coach of the Year"*.
# This presents multiple challenges:
#
# - **Separation:** Coach and team awards should be filtered out and managed in separate datasets.
# - **Distinct attributes:** Players, coaches, and teams have different performance metrics and contexts; combining them leads to invalid comparisons.
# - **Modeling implications:** Predictive models should be trained separately for each award type (e.g., player awards vs. coach awards vs. team awards).
#
# #### 2. Inconsistent Award Naming — Kim Perrot Sportsmanship Award
#
# The dataset contains inconsistent naming for the same award:
#
# - `'Kim Perrot Sportsmanship'` (shortened form)
# - `'Kim Perrot Sportsmanship Award'` (full form)
#
# **Impact if not corrected:**
# - Award counts and frequencies will be split across two labels.
# - Analyses will incorrectly treat them as separate awards.
# - Predictive models may learn misleading patterns.
#
# #### Solution
#
# Standardize all naming variants to a single, consistent label:
# **`'Kim Perrot Sportsmanship Award'`**
#
# Outside of that we see that there are neither duplicates nor nulls.
# With this we conclude that we will need to explore the teams, players and coaches data.
# But first lets visualize a bit more.

# %% [markdown]
# ### Data Visualization ✅
#
# Let's visualize some key patterns in the awards dataset that will help us understand:
# 1. **Award frequency** - Which awards are given most often?
# 2. **Temporal trends** - How has award distribution changed over time?
# 3. **Repeat winners** - Do some players/coaches win multiple times?
# 4. **Award diversity** - Is there concentration among few winners or broad distribution?

# %%
# Visualize awards dataset - comprehensive visualizations
visualize_awards(datasets)

# %% [markdown]
# ### Key Observations From Visualization ✅
#
# The comprehensive visualizations reveal several important patterns and data characteristics:
#
# #### 1. **Temporal Patterns**
# - Awards are consistently distributed across years (around 3-4 awards per season)
# - Some years show spikes in award count, particularly years with special recognitions
#
# #### 2. **Winner Concentration**
# - **Repeat winners** represent a significant portion of award recipients
# - A small elite group of players dominate multiple awards (e.g., top player has 10 awards)
# - This indicates strong performance consistency among top athletes
#
# #### 3. **Award Type Distribution**
# - Regular seasonal awards (MVP, DPOY, ROY, etc.) are given annually
# - Most awards follow a **one-winner-per-year** pattern
#
# #### 4. **Special Case: WNBA All-Decade Team**
# From the heatmap analysis, we identified a **critical modeling challenge**:
#
# - The **WNBA All-Decade Team** award was given **only once** (in a specific year)
# - However, it had **multiple recipients**: 10 team selections + 5 honorable mentions = **15 winners**
# - Similarly, the **WNBA All Decade Team Honorable Mention** also has multiple winners
#
# **Modeling Implications:**
# - This award type requires **different treatment** than traditional awards
# - Standard binary classification (winner vs non-winner) assumes one winner per year
# - For multi-winner awards, we need either:
#   - **Multi-label classification** (predict top-N players)
#   - **Ranking/Recommendation approach** (score all candidates, select top-K)

# %% [markdown]
# ## Players Analysis ✅

# %% [markdown]
# ### Statistical analysis ✅
#
# To predict if the player is a candidate to the award we will focus on its performance on the season, not really mattering the team it played so we should merge its player_teams entries of the same season.
#
# Lets now analyse the players and the players_teams datasets.

# %%
# Explore the players dataset - biographical and physical attributes
explore_players(datasets)

# %% [markdown]
# ### Key Observations From Statistics ✅
#
# Based on the detailed exploration, the following **key findings and recommendations** were identified:
#
# #### **Columns to REMOVE** (Not useful for modeling)
#
# 1. **`collegeOther`** – 98.77% missing values; almost entirely null.
# 2. **`firstseason`** – Single constant value (all zeros); provides no information.
# 3. **`lastseason`** – Single constant value (all zeros); provides no information.
# 4. **`deathDate`** – Only 4 valid entries; the rest are `'0000-00-00'`, not relevant for active players.
#
# #### **Columns with DATA QUALITY ISSUES**
#
# 1. **`college`** – 18.70% missing (167/893 records).
# 2. **`pos` (Position)** – 8.73% missing (78/893 records).
# 3. **`height`** – Some values are `0`, representing invalid measurements.
# 4. **`weight`** – Some values are `0`, representing invalid measurements.
# 5. **`birthDate`** – 9.40% missing (84/893 records).
#
# #### **Columns to KEEP**
#
# 1. **`bioID`** – Primary key (100% unique); essential for joining with other datasets.
# 2. **`pos`** – Player position (G/F/C); relevant categorical feature (after cleaning).
# 3. **`height`** – Key physical attribute (retain after cleaning zero values).
# 4. **`weight`** – Key physical attribute (retain after cleaning zero values).
# 5. **`college`** – Potentially relevant for skill-level insights; keep with imputation.
# 6. **`birthDate`** – Useful for calculating age (after cleaning invalid entries).
#
# #### **Key Issues Identified**
#
# - **No performance data:** This dataset contains only biographical and physical attributes — no gameplay or performance metrics.
# - **Integration required:** Must be merged with `players_teams` to incorporate performance-based features.

# %% [markdown]
# ## Players_Teams Dataset Analysis ✅

# %% [markdown]
# ### Statistical Analysis ✅

# %%
# Explore players_teams dataset - performance statistics
explore_players_teams(datasets)

# %% [markdown]
# ### Key Observations From Statistics ✅
#
# The data is clean, with no missing or duplicate values, and all columns are properly typed. Around 3.9% of player-season entries involve players who played for multiple teams in the same year, which will require aggregation before modeling.
#
# Overall, the dataset provides a solid foundation for analyzing player performance and predicting award outcomes, with consistent coverage and high data quality.

# %% [markdown]
# ### Data visualization ✅

# %%
# Comprehensive Players_Teams Visualizations - distributions and relationships
visualize_players_teams(datasets)

# %% [markdown]
# ### Outlier Analysis ✅
#
# Identifying outliers is crucial for understanding extreme values in our data. For award prediction, extreme performers are often award winners, so we need to handle outliers carefully.

# %%
# Outlier-Focused Visualization
visualize_players_teams_outliers(datasets)

# %% [markdown]
# ## Coaches Dataset Analysis ✅

# %% [markdown]
# ### Statistical Analysis ✅

# %%
# Explore coaches dataset
explore_coaches(datasets)

# %% [markdown]
# ### Data Visualization ✅

# %%
# Visualize coaches data
visualize_coaches(datasets)

# %% [markdown]
# # Data Preparation (DP) ✅

# %% [markdown]
# ## DP1: Data Integration ✅
#
# Document the data integration process including format conversion and entity matching.

# %%
# Log data integration process - format conversion and entity matching
log_data_integration(datasets)

# %% [markdown]
# ## DP2: Data Quality Assessment ✅
#
# Comprehensive 6-dimension data quality assessment covering:
# 1. **Accuracy** - Value range validation, domain constraint checks
# 2. **Completeness** - Missing value analysis
# 3. **Consistency** - Cross-field validation
# 4. **Uniqueness** - Duplicate detection
# 5. **Timeliness** - Data freshness analysis
# 6. **Validity** - Data type and categorical value checks

# %%
# Assess data quality for each dataset
for name, df in datasets.items():
    print(f"\n{'='*80}")
    print(f"QUALITY ASSESSMENT: {name}")
    print("=" * 80)
    quality_report = assess_data_quality(df, dataset_name=name)

# %% [markdown]
# ## Aggregation and Merging ✅
#
# Players who played for multiple teams in a season need their statistics aggregated. We then merge with biographical data and awards.

# %%
# Aggregate player-team statistics by player and year
players_aggregated = aggregate_players_teams(datasets["players_teams"])
print(f"Aggregated player-seasons: {players_aggregated.shape}")

# %%
# Merge with biographical info
players_complete = merge_players_with_bio(players_aggregated, datasets["players"])
print(f"Players with bio info: {players_complete.shape}")

# %%
# Separate player and coach awards
player_awards = datasets["awards_players"][
    ~datasets["awards_players"]["award"].str.contains("Coach", case=False)
].copy()
coach_awards = datasets["awards_players"][
    datasets["awards_players"]["award"].str.contains("Coach", case=False)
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
# ## DP3: Redundancy Removal ✅
#
# Systematic redundancy removal using:
# 1. **High correlation removal** (> threshold)
# 2. **Variance Inflation Factor (VIF)** for multicollinearity
# 3. **Near-zero variance removal**

# %%
# Remove redundant features
final_players_clean, redundancy_report = remove_redundancy(
    final_players, correlation_threshold=0.95, vif_threshold=10.0, verbose=True
)
print(f"After redundancy removal: {final_players_clean.shape}")

# %% [markdown]
# ## DP5: Outlier Handling ✅
#
# Complex outlier detection and handling using:
# 1. **IQR-based detection** (univariate)
# 2. **Isolation Forest** (multivariate)
# 3. **Domain-specific constraints** (basketball rules)
#
# **Note:** For award prediction, we flag but preserve statistical outliers since extreme performance is the signal we need.

# %%
# Handle outliers with domain-aware approach
final_players_processed, outlier_report = handle_outliers(
    final_players_clean, method="hybrid", contamination=0.05, verbose=True
)
print(f"After outlier handling: {final_players_processed.shape}")

# %% [markdown]
# ## Data Verification ✅

# %%
# Verify final data quality
processed_datasets = {
    "players_with_awards": final_players_processed,
    "coaches_with_awards": final_coaches,
}
verify_data_quality(processed_datasets)

# %% [markdown]
# ## Create Award-Specific Datasets ✅
#
# Create separate datasets for each award type to enable specialized modeling.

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
# ## Feature Engineering ✅
#
# Create award-specific engineered features including impact scores and efficiency metrics.

# %%
# Apply enhanced features (impact score)
award_datasets = apply_enhanced_features(award_datasets)

# %%
# Engineer award-specific features
award_datasets = engineer_award_features(award_datasets)

# %% [markdown]
# ## DP8: Domain Sampling ✅
#
# Apply award-specific conditions for candidate filtering based on domain knowledge.

# %%
# Apply universal filtering (minimum games, etc.)
award_datasets = apply_universal_filtering(award_datasets)

# %%
# Apply award-specific conditions
award_datasets = apply_award_conditions(award_datasets)

# %% [markdown]
# ## Temporal Windowing ✅
#
# Create sliding window samples for proper temporal validation (train on past, test on future).

# %%
# Create temporal samples for all award datasets
award_samples = create_award_samples(award_datasets, window_size=4)

print("\nTemporal windows created:")
for name, windows in award_samples.items():
    print(f"  - {name}: {len(windows)} windows")

# %% [markdown]
# # Predictive Modeling (PM) ✅

# %% [markdown]
# ## Feature Selection ✅
#
# Combined filter + wrapper feature selection pipeline:
# - **Filter methods:** ANOVA F-test for univariate feature ranking
# - **Wrapper methods:** Recursive Feature Elimination (RFE) with multiple models

# %%
# Run windowed feature selection
# Returns tuple: (feature_sets, rankings)
windowed_feature_sets, windowed_rankings = run_windowed_feature_selection(award_samples)

# %%
# Get stable features across all windows
stable_features = get_stable_features(windowed_feature_sets, top_n=30)

print(f"\n✅ Selected {len(stable_features)} stable features:")
for i, feat in enumerate(stable_features[:10], 1):
    print(f"  {i}. {feat}")
if len(stable_features) > 10:
    print(f"  ... and {len(stable_features) - 10} more")

# %% [markdown]
# ## Baseline Comparison ✅
#
# Evaluate baseline models for comparison:
# 1. **Random classifier** (uniform random predictions)
# 2. **Majority class** (always predict most common class)
# 3. **Stratified random** (random respecting class distribution)
# 4. **Domain heuristic** (highest stats prediction)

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
# ## Model Training and Evaluation ✅
#
# Train and evaluate multiple models:
# - **Logistic Regression** - Simple baseline with L1/L2 regularization
# - **Random Forest** - Ensemble of decision trees
# - **Gradient Boosting** - Sequential boosting ensemble
# - **XGBoost** - Optimized gradient boosting
# - **Decision Tree** - White-box model for interpretability

# %%
# Run model testing across all windows
windowed_results, model_predictions = run_model_testing(
    award_samples, windowed_feature_sets
)

# %% [markdown]
# ## Ranking-Based Prediction ✅
#
# For award prediction, ranking players is often more useful than binary classification.
# We evaluate models on their ability to rank the actual winner highly.

# %%
# Run ranking-based prediction
ranking_results, ranking_predictions = run_ranking_prediction(
    award_samples, windowed_feature_sets
)

# %% [markdown]
# ## Statistical Significance Tests ✅
#
# Perform statistical significance tests on model performance:
# 1. **Paired t-test** between models
# 2. **Wilcoxon signed-rank test** (non-parametric alternative)
# 3. **Confidence intervals** for performance metrics

# %%
# Print summary statistics
print_summary_statistics(windowed_results, ranking_results)

# %% [markdown]
# ## Visualization of Results ✅
#
# Generate comprehensive visualizations of model performance.

# %%
# Generate all visualization plots
generate_all_plots(ranking_results)

# %% [markdown]
# ## Hyperparameter Tuning ✅
#
# Fine-tune the best performing models using RandomizedSearchCV.

# %%
# Tune hyperparameters for best performing models (on first dataset)
for dataset_name, windows in list(award_samples.items())[
    :1
]:  # First dataset only for demo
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

                print(f"\n{'='*80}")
                print(f"HYPERPARAMETER TUNING: {dataset_name}")
                print("=" * 80)

                tuned_models, tuning_results = tune_hyperparameters(
                    X_train, y_train, n_iter=10, cv=3, verbose=1
                )

# %% [markdown]
# ## Feature Importance Analysis ✅
#
# Analyze feature importance with domain-specific interpretation:
# - **Model-native importance** (for tree-based models)
# - **Permutation importance** (model-agnostic)
#
# Domain interpretation for basketball awards:
# - **points:** Offensive dominance → MVP indicator
# - **rebounds:** Dominant rebounders win awards
# - **assists:** Playmakers recognized
# - **defense_score:** DPOY candidates

# %%
# Analyze feature importance for the tuned models
for dataset_name, windows in list(award_samples.items())[:1]:  # First dataset
    if windows:
        window = windows[0]
        target_cols = [c for c in window["train_df"].columns if c.startswith("won_")]
        if target_cols and tuned_models:
            feature_cols = [
                c for c in stable_features if c in window["train_df"].columns
            ]
            if feature_cols:
                X_test = window["test_df"][feature_cols].copy()
                y_test = window["test_df"][target_cols[0]]

                # Use the best tuned model
                for model_name, model in list(tuned_models.items())[:1]:
                    print(f"\n{'='*80}")
                    print(f"FEATURE IMPORTANCE: {dataset_name} - {model_name}")
                    print("=" * 80)

                    analyze_feature_importance(
                        model,
                        feature_cols,
                        X_test,
                        y_test,
                        model_name=model_name,
                        verbose=True,
                    )

# %% [markdown]
# ## White-Box Model Analysis ✅
#
# Analyze decision tree models for interpretability:
# - Extract decision rules as text
# - Identify key split points
# - Domain-relevant interpretation

# %%
# Train and analyze a decision tree for interpretability
from sklearn.tree import DecisionTreeClassifier

for dataset_name, windows in list(award_samples.items())[:1]:  # First dataset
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
# # Predictive Modeling Summary (PM) ✅
#
# ## Key Results
#
# 1. **Feature Selection:** Identified stable predictive features across multiple windows
# 2. **Model Performance:** Tree-based ensemble methods (XGBoost, Gradient Boosting) consistently outperform baselines
# 3. **Interpretability:** Decision tree analysis reveals key decision rules for award prediction
# 4. **Domain Insights:** Points, minutes, and efficiency metrics are top predictors across most award types
#
# ## Recommendations
#
# 1. Use ensemble methods for production deployment
# 2. Consider ranking approach for awards with multiple potential winners
# 3. Regular retraining as new season data becomes available
# 4. Monitor for concept drift in player performance patterns

# %%
print("\n" + "=" * 80)
print("✅ AWARD WINNING PREDICTION ANALYSIS COMPLETE")
print("=" * 80)
