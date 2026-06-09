# -*- coding: utf-8 -*-
"""
Created on Fri Jun  5 11:12:21 2026

@author: H.A.R
"""

# -*- coding: utf-8 -*-
"""
Statistical Analysis for Article 1 Results
Using FOLD-LEVEL data (540 observations) for more robust statistics
Run this after the consolidation script
"""

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, f_oneway, friedmanchisquare, wilcoxon
from scipy.stats import ttest_ind

print("=" * 80)
print("STATISTICAL ANALYSIS FOR ARTICLE 1")
print("Using Fold-Level Data (540 observations)")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================

# Load fold-level data (540 rows)
fold_data_path = r"D:\Homo\Results\Consolidated_Results\All_Fold_Level_Results.csv"
print(f"\n📁 Loading fold-level data from: {fold_data_path}")
fold_df = pd.read_csv(fold_data_path)
print(f"   Shape: {fold_df.shape[0]} rows, {fold_df.shape[1]} columns")
print(f"   Columns: {fold_df.columns.tolist()}")

# Load summary statistics (54 configurations)
summary_path = r"D:\Homo\Results\Consolidated_Results\Fold_Level_Summary_Statistics.csv"
print(f"\n📁 Loading summary statistics from: {summary_path}")
summary_df = pd.read_csv(summary_path)
print(f"   Shape: {summary_df.shape[0]} rows")

# Load test results (54 rows)
test_path = r"D:\Homo\Results\Consolidated_Results\All_Test_Results_Combined.csv"
print(f"\n📁 Loading test results from: {test_path}")
test_df = pd.read_csv(test_path)
print(f"   Shape: {test_df.shape[0]} rows")

# ============================================================================
# METHOD NAMES
# ============================================================================

print("\n" + "=" * 80)
print("METHOD NAMES IN DATASET")
print("=" * 80)
unique_methods = fold_df['model'].unique()
print(f"Unique models: {unique_methods.tolist()}")

unique_component_types = fold_df['component_type'].unique()
print(f"Component types: {unique_component_types.tolist()}")

unique_architectures = fold_df['architecture'].unique()
print(f"Architectures: {unique_architectures.tolist()}")

# ============================================================================
# 1. FRIEDMAN TEST (Non-parametric, for repeated measures)
# Compares all 6 models across the 540 observations
# ============================================================================

print("\n" + "=" * 80)
print("1. FRIEDMAN TEST - Comparing All 6 Models")
print("=" * 80)

# Prepare data for Friedman test (group by fold and experiment combination)
# Create a pivot where rows = unique (learning_rate, batch_size, fold) and columns = models
fold_df['unique_fold_id'] = fold_df['experiment'] + '_fold_' + fold_df['Fold'].astype(str)

# Pivot to get MCC values for each model per unique fold
pivot_data = fold_df.pivot_table(
    index='unique_fold_id',
    columns='model',
    values='MCC'
).dropna()

print(f"  Pivot shape: {pivot_data.shape[0]} rows (unique folds) × {pivot_data.shape[1]} columns (models)")

# Perform Friedman test
models_list = [pivot_data[model].values for model in pivot_data.columns]
friedman_stat, friedman_p = friedmanchisquare(*models_list)

print(f"\n  Friedman test: χ² = {friedman_stat:.2f}, p = {friedman_p:.6f}")
if friedman_p < 0.05:
    print(f"  ✓ Significant difference among models (p < 0.05)")
else:
    print(f"  ✗ No significant difference among models")

# ============================================================================
# 2. STANDARD MLP vs RESMLP (Mann-Whitney U Test)
# Using fold-level data (540 observations)
# ============================================================================

print("\n" + "=" * 80)
print("2. STANDARD MLP vs RESMLP (All variants combined)")
print("=" * 80)

standard_mcc = fold_df[fold_df['architecture'] == 'Standard MLP']['MCC'].values
resmlp_mcc = fold_df[fold_df['architecture'] == 'ResMLP']['MCC'].values

print(f"  Standard MLP (n={len(standard_mcc)}): mean MCC = {standard_mcc.mean():.4f} ± {standard_mcc.std():.4f}")
print(f"  ResMLP (n={len(resmlp_mcc)}): mean MCC = {resmlp_mcc.mean():.4f} ± {resmlp_mcc.std():.4f}")

# Mann-Whitney U test
stat, p_value = mannwhitneyu(standard_mcc, resmlp_mcc, alternative='two-sided')
print(f"\n  Mann-Whitney U test: statistic = {stat:.2f}, p = {p_value:.6f}")
if p_value < 0.05:
    print(f"  ✓ Significant difference (p < 0.05)")
else:
    print(f"  ✗ No significant difference")

# Effect size (Cohen's d)
from numpy import std, mean, sqrt
def cohens_d(x1, x2):
    n1, n2 = len(x1), len(x2)
    pooled_std = sqrt(((n1-1)*x1.std()**2 + (n2-1)*x2.std()**2) / (n1+n2-2))
    return (x1.mean() - x2.mean()) / pooled_std

d = cohens_d(standard_mcc, resmlp_mcc)
print(f"  Cohen's d = {d:.4f} ({'small' if abs(d)<0.2 else 'medium' if abs(d)<0.5 else 'large' if abs(d)<0.8 else 'very large'})")

# ============================================================================
# 3. COMPONENT COMPARISON (Base vs Gate vs Full)
# One-way ANOVA on fold-level data
# ============================================================================

print("\n" + "=" * 80)
print("3. COMPONENT COMPARISON (Base vs Gate vs Full)")
print("=" * 80)

base_mcc = fold_df[fold_df['component_type'] == 'Base']['MCC'].values
gate_mcc = fold_df[fold_df['component_type'] == 'Gate']['MCC'].values
full_mcc = fold_df[fold_df['component_type'] == 'Full']['MCC'].values

print(f"  Base models (n={len(base_mcc)}): mean MCC = {base_mcc.mean():.4f} ± {base_mcc.std():.4f}")
print(f"  Gate models (n={len(gate_mcc)}): mean MCC = {gate_mcc.mean():.4f} ± {gate_mcc.std():.4f}")
print(f"  Full models (n={len(full_mcc)}): mean MCC = {full_mcc.mean():.4f} ± {full_mcc.std():.4f}")

# One-way ANOVA
f_stat, p_anova = f_oneway(base_mcc, gate_mcc, full_mcc)
print(f"\n  One-way ANOVA: F = {f_stat:.2f}, p = {p_anova:.6f}")

if p_anova < 0.05:
    print(f"  ✓ Significant difference between component types")
    
    # Post-hoc pairwise comparisons with Bonferroni correction
    from scipy.stats import ttest_ind
    
    # Base vs Gate
    _, p_bg = ttest_ind(base_mcc, gate_mcc)
    # Base vs Full
    _, p_bf = ttest_ind(base_mcc, full_mcc)
    # Gate vs Full
    _, p_gf = ttest_ind(gate_mcc, full_mcc)
    
    # Bonferroni correction (3 comparisons)
    alpha_bonferroni = 0.05 / 3
    
    print(f"\n  Post-hoc t-tests (Bonferroni corrected α = {alpha_bonferroni:.5f}):")
    print(f"    Base vs Gate: p = {p_bg:.6f} -> {'Significant' if p_bg < alpha_bonferroni else 'Not significant'}")
    print(f"    Base vs Full: p = {p_bf:.6f} -> {'Significant' if p_bf < alpha_bonferroni else 'Not significant'}")
    print(f"    Gate vs Full: p = {p_gf:.6f} -> {'Significant' if p_gf < alpha_bonferroni else 'Not significant'}")
    
    # Effect sizes
    d_bg = cohens_d(base_mcc, gate_mcc)
    d_bf = cohens_d(base_mcc, full_mcc)
    d_gf = cohens_d(gate_mcc, full_mcc)
    print(f"\n  Cohen's d effect sizes:")
    print(f"    Base vs Gate: d = {d_bg:.4f}")
    print(f"    Base vs Full: d = {d_bf:.4f}")
    print(f"    Gate vs Full: d = {d_gf:.4f}")
else:
    print(f"  ✗ No significant difference between component types")

# ============================================================================
# 4. LEARNING RATE EFFECT (One-way ANOVA)
# ============================================================================

print("\n" + "=" * 80)
print("4. LEARNING RATE EFFECT")
print("=" * 80)

for lr in [0.0001, 0.001, 0.01]:
    lr_data = fold_df[fold_df['learning_rate'] == lr]['MCC'].values
    print(f"  LR={lr}: mean MCC = {lr_data.mean():.4f} ± {lr_data.std():.4f} (n={len(lr_data)})")

# One-way ANOVA across learning rates
lr_groups = [fold_df[fold_df['learning_rate'] == lr]['MCC'].values for lr in [0.0001, 0.001, 0.01]]
f_stat_lr, p_lr = f_oneway(*lr_groups)
print(f"\n  One-way ANOVA: F = {f_stat_lr:.2f}, p = {p_lr:.6f}")
if p_lr < 0.05:
    print(f"  ✓ Significant difference across learning rates")
else:
    print(f"  ✗ No significant difference across learning rates")

# ============================================================================
# 5. BATCH SIZE EFFECT (One-way ANOVA)
# ============================================================================

print("\n" + "=" * 80)
print("5. BATCH SIZE EFFECT")
print("=" * 80)

for bs in [32, 64, 128]:
    bs_data = fold_df[fold_df['batch_size'] == bs]['MCC'].values
    print(f"  BS={bs}: mean MCC = {bs_data.mean():.4f} ± {bs_data.std():.4f} (n={len(bs_data)})")

# One-way ANOVA across batch sizes
bs_groups = [fold_df[fold_df['batch_size'] == bs]['MCC'].values for bs in [32, 64, 128]]
f_stat_bs, p_bs = f_oneway(*bs_groups)
print(f"\n  One-way ANOVA: F = {f_stat_bs:.2f}, p = {p_bs:.6f}")
if p_bs < 0.05:
    print(f"  ✓ Significant difference across batch sizes")
else:
    print(f"  ✗ No significant difference across batch sizes")

# ============================================================================
# 6. DETAILED MODEL RANKING (Using summary statistics)
# ============================================================================

print("\n" + "=" * 80)
print("6. DETAILED MODEL RANKING (by CV MCC)")
print("=" * 80)

# Group by model and hyperparameters
model_ranking = summary_df.groupby(['model', 'learning_rate', 'batch_size']).agg({
    'MCC_mean': 'first',
    'MCC_std': 'first',
    'F1_mean': 'first',
    'AUC_mean': 'first'
}).reset_index()

model_ranking = model_ranking.sort_values('MCC_mean', ascending=False)
print("\n🏆 Top 10 Model Configurations:")
print(model_ranking.head(10)[['model', 'learning_rate', 'batch_size', 'MCC_mean', 'MCC_std']].to_string(index=False))

# ============================================================================
# 7. CV vs TEST CORRELATION (Pearson correlation)
# ============================================================================

print("\n" + "=" * 80)
print("7. CV vs TEST CORRELATION (Cross-Species Generalization)")
print("=" * 80)

# Create mapping from summary_df to test_df
# summary_df has: model, learning_rate, batch_size, MCC_mean
# test_df has: Method, learning_rate, batch_size, Test_MCC

# Ensure consistent naming
test_df_renamed = test_df.rename(columns={'Method': 'model'})

# Merge
merged = pd.merge(
    summary_df[['model', 'learning_rate', 'batch_size', 'MCC_mean']],
    test_df_renamed[['model', 'learning_rate', 'batch_size', 'Test_MCC']],
    on=['model', 'learning_rate', 'batch_size'],
    how='inner'
)

print(f"  Merged data: {merged.shape[0]} configurations")

# Pearson correlation
mcc_corr = merged['MCC_mean'].corr(merged['Test_MCC'])
print(f"\n  MCC correlation: r = {mcc_corr:.4f}")
print(f"  R² = {mcc_corr**2:.4f}")

# ============================================================================
# 8. BEST MODEL IDENTIFICATION
# ============================================================================

print("\n" + "=" * 80)
print("8. BEST MODEL IDENTIFICATION")
print("=" * 80)

# Best by CV (using fold-level data)
best_cv_model = fold_df.groupby('model')['MCC'].agg(['mean', 'std']).sort_values('mean', ascending=False)
print("\n🏆 Best by CV Performance (across all hyperparameters):")
print(best_cv_model.head(3).to_string())

# Best by Test
best_test_model = test_df_renamed.groupby('model')['Test_MCC'].agg(['mean', 'std']).sort_values('mean', ascending=False)
print("\n🏆 Best by Test Performance (Rat):")
print(best_test_model.head(3).to_string())

# Best generalization (smallest CV-Test gap)
merged['gap'] = abs(merged['MCC_mean'] - merged['Test_MCC'])
best_generalization = merged.loc[merged['gap'].idxmin()]
print(f"\n🏆 Best Cross-Species Generalization:")
print(f"  Model: {best_generalization['model']}")
print(f"  CV MCC: {best_generalization['MCC_mean']:.4f}")
print(f"  Test MCC: {best_generalization['Test_MCC']:.4f}")
print(f"  Gap: {best_generalization['gap']:.4f}")

# ============================================================================
# 9. SUMMARY STATISTICS FOR PAPER
# ============================================================================

print("\n" + "=" * 80)
print("9. SUMMARY STATISTICS FOR PAPER")
print("=" * 80)

# Overall statistics (using fold-level data)
print(f"\n📊 Overall CV Performance (all 540 fold-level observations):")
print(f"  Mean MCC: {fold_df['MCC'].mean():.4f} ± {fold_df['MCC'].std():.4f}")
print(f"  Mean F1: {fold_df['F1'].mean():.4f} ± {fold_df['F1'].std():.4f}")
print(f"  Mean AUC: {fold_df['AUC'].mean():.4f} ± {fold_df['AUC'].std():.4f}")

# Per architecture
print(f"\n📊 Per Architecture Performance:")
for arch in ['Standard MLP', 'ResMLP']:
    arch_data = fold_df[fold_df['architecture'] == arch]['MCC']
    print(f"  {arch}: {arch_data.mean():.4f} ± {arch_data.std():.4f}")

# Per component type
print(f"\n📊 Per Component Type Performance:")
for comp in ['Base', 'Gate', 'Full']:
    comp_data = fold_df[fold_df['component_type'] == comp]['MCC']
    print(f"  {comp}: {comp_data.mean():.4f} ± {comp_data.std():.4f}")

# ============================================================================
# SAVE STATISTICAL RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("10. SAVING STATISTICAL RESULTS")
print("=" * 80)

stats_summary = {
    'Test': [
        'Friedman Test (All 6 models)',
        'Standard MLP vs ResMLP',
        'Base vs Gate vs Full (ANOVA)',
        'Base vs Gate (t-test)',
        'Base vs Full (t-test)',
        'Gate vs Full (t-test)',
        'Learning Rate effect',
        'Batch Size effect',
        'CV-Test Correlation (MCC)'
    ],
    'Statistic': [
        f'χ² = {friedman_stat:.2f}',
        f'U = {stat:.2f}',
        f'F = {f_stat:.2f}',
        f't = {d_bg:.2f}',
        f't = {d_bf:.2f}',
        f't = {d_gf:.2f}',
        f'F = {f_stat_lr:.2f}',
        f'F = {f_stat_bs:.2f}',
        f'r = {mcc_corr:.4f}'
    ],
    'P-Value': [
        f'{friedman_p:.6f}',
        f'{p_value:.6f}',
        f'{p_anova:.6f}',
        f'{p_bg:.6f}',
        f'{p_bf:.6f}',
        f'{p_gf:.6f}',
        f'{p_lr:.6f}',
        f'{p_bs:.6f}',
        'N/A'
    ],
    'Significant (α=0.05)': [
        'Yes' if friedman_p < 0.05 else 'No',
        'Yes' if p_value < 0.05 else 'No',
        'Yes' if p_anova < 0.05 else 'No',
        'Yes' if p_bg < 0.05/3 else 'No',
        'Yes' if p_bf < 0.05/3 else 'No',
        'Yes' if p_gf < 0.05/3 else 'No',
        'Yes' if p_lr < 0.05 else 'No',
        'Yes' if p_bs < 0.05 else 'No',
        'N/A'
    ]
}

stats_df = pd.DataFrame(stats_summary)
stats_output_path = r"D:\Homo\Results\Consolidated_Results\Statistical_Summary_Fold_Level.csv"
stats_df.to_csv(stats_output_path, index=False)
print(f"\n✅ Statistical summary saved to: {stats_output_path}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("STATISTICAL ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\n📁 Output files saved in: D:\\Homo\\Results\\Consolidated_Results\\")
print(f"   - Statistical_Summary_Fold_Level.csv")
print("\n📊 Key Findings:")
print(f"   - Friedman test (all 6 models): χ² = {friedman_stat:.2f}, p = {friedman_p:.6f}")
print(f"   - Standard MLP vs ResMLP: p = {p_value:.6f} ({'significant' if p_value < 0.05 else 'not significant'})")
print(f"   - Base vs Gate: p = {p_bg:.6f} ({'significant' if p_bg < 0.05/3 else 'not significant'})")
print(f"   - Base vs Full: p = {p_bf:.6f} ({'significant' if p_bf < 0.05/3 else 'not significant'})")
print(f"   - Gate vs Full: p = {p_gf:.6f} ({'significant' if p_gf < 0.05/3 else 'not significant'})")
print(f"   - CV-Test correlation: r = {mcc_corr:.4f}")
print("=" * 80)