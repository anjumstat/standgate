# -*- coding: utf-8 -*-
"""
Per-Configuration Friedman Test for Article 1
Compares 6 models at each (Learning Rate, Batch Size) combination
Accounts for paired data (same 10 folds across all models)
"""

import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

print("=" * 80)
print("PER-CONFIGURATION FRIEDMAN TEST")
print("Comparing 6 models at each (LR, BS) combination")
print("Accounts for paired data (same 10 folds across models)")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================

fold_data_path = r"D:\Homo\Results\Consolidated_Results\All_Fold_Level_Results.csv"
df = pd.read_csv(fold_data_path)

print(f"\n📁 Data loaded: {df.shape[0]} rows")
print(f"   Models: {df['model'].unique().tolist()}")
print(f"   Learning rates: {sorted(df['learning_rate'].unique())}")
print(f"   Batch sizes: {sorted(df['batch_size'].unique())}")

# ============================================================================
# PER-CONFIGURATION ANALYSIS
# ============================================================================

# Get unique configurations
configs = df[['learning_rate', 'batch_size']].drop_duplicates()

results = []

for _, config in configs.iterrows():
    lr = config['learning_rate']
    bs = config['batch_size']
    
    print(f"\n{'='*60}")
    print(f"CONFIGURATION: LR={lr}, BS={bs}")
    print(f"{'='*60}")
    
    # Filter data for this configuration
    config_df = df[(df['learning_rate'] == lr) & (df['batch_size'] == bs)]
    
    # Get list of models
    models = sorted(config_df['model'].unique())
    print(f"\n  Models: {models}")
    
    # Create pivot: rows = folds, columns = models
    pivot_data = config_df.pivot_table(
        index='Fold',
        columns='model',
        values='MCC'
    ).dropna()
    
    print(f"  Pivot shape: {pivot_data.shape[0]} folds × {pivot_data.shape[1]} models")
    
    # Display mean MCC for each model
    print(f"\n  📊 Mean MCC (± Std) across 10 folds:")
    for model in models:
        mean_mcc = pivot_data[model].mean()
        std_mcc = pivot_data[model].std()
        print(f"      {model:20s}: {mean_mcc:.4f} ± {std_mcc:.4f}")
    
    # ========================================================================
    # Friedman Test (compares all models simultaneously)
    # ========================================================================
    models_list = [pivot_data[model].values for model in models]
    friedman_stat, friedman_p = friedmanchisquare(*models_list)
    
    print(f"\n  📈 FRIEDMAN TEST (All 6 models):")
    print(f"      χ² = {friedman_stat:.2f}, p = {friedman_p:.6f}")
    
    if friedman_p < 0.05:
        print(f"      ✓ Significant difference among models (p < 0.05)")
    else:
        print(f"      ✗ No significant difference among models")
    
    # ========================================================================
    # Find best model (highest mean MCC)
    # ========================================================================
    mean_scores = pivot_data.mean().sort_values(ascending=False)
    best_model = mean_scores.index[0]
    best_score = mean_scores.iloc[0]
    second_model = mean_scores.index[1] if len(mean_scores) > 1 else None
    
    print(f"\n  🏆 Best Model: {best_model} (MCC = {best_score:.4f})")
    
    # ========================================================================
    # Pairwise Comparisons (Wilcoxon signed-rank)
    # ========================================================================
    print(f"\n  📊 Pairwise Comparisons (Wilcoxon signed-rank, Bonferroni corrected):")
    
    # Bonferroni correction: 6 models → 15 pairwise comparisons
    alpha = 0.05
    n_comparisons = 15
    alpha_corrected = alpha / n_comparisons
    
    print(f"      Significance level: α = {alpha}")
    print(f"      Bonferroni corrected α = {alpha_corrected:.5f} (for {n_comparisons} comparisons)")
    
    significant_pairs = []
    
    for i, model1 in enumerate(models):
        for model2 in models[i+1:]:
            scores1 = pivot_data[model1].values
            scores2 = pivot_data[model2].values
            stat, p_val = wilcoxon(scores1, scores2)
            
            is_significant = p_val < alpha_corrected
            
            if is_significant:
                significant_pairs.append((model1, model2, p_val))
            
            # Only print comparisons involving best model or significant ones
            if model1 == best_model or model2 == best_model or is_significant:
                print(f"      {model1:20s} vs {model2:20s}: p = {p_val:.6f} -> {'Significant' if is_significant else 'Not significant'}")
    
    # ========================================================================
    # Store results
    # ========================================================================
    results.append({
        'learning_rate': lr,
        'batch_size': bs,
        'friedman_chi2': friedman_stat,
        'friedman_p': friedman_p,
        'significant': friedman_p < 0.05,
        'best_model': best_model,
        'best_mcc': best_score,
        'second_best': second_model,
        'n_significant_pairs': len(significant_pairs),
        'top_pairs': str(significant_pairs[:3]) if significant_pairs else 'None'
    })

# ============================================================================
# SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY: FRIEDMAN TEST RESULTS PER CONFIGURATION")
print("=" * 80)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# ============================================================================
# BEST MODEL ACROSS CONFIGURATIONS
# ============================================================================

print("\n" + "=" * 80)
print("BEST MODEL FREQUENCY")
print("=" * 80)

best_model_counts = results_df['best_model'].value_counts()
print("\n🏆 How often each model was best across 9 configurations:")
for model, count in best_model_counts.items():
    print(f"  {model}: {count}/9 configurations ({count/9*100:.1f}%)")

# ============================================================================
# SIGNIFICANT DIFFERENCES SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("SIGNIFICANT DIFFERENCES SUMMARY")
print("=" * 80)

significant_configs = results_df[results_df['significant']]
print(f"\n  Configurations with significant differences: {len(significant_configs)}/9")
print(f"  Configurations without significant differences: {9 - len(significant_configs)}/9")

# ============================================================================
# SAVE RESULTS
# ============================================================================

output_path = r"D:\Homo\Results\Consolidated_Results\Per_Configuration_Friedman_Results.csv"
results_df.to_csv(output_path, index=False)
print(f"\n✅ Results saved to: {output_path}")

# ============================================================================
# KEY INSIGHTS
# ============================================================================

print("\n" + "=" * 80)
print("KEY INSIGHTS")
print("=" * 80)

# Most common best model
most_common_best = best_model_counts.index[0] if len(best_model_counts) > 0 else "None"
print(f"\n  • Most frequently best model: {most_common_best}")

# Check if Gate models outperform Base
gate_vs_base = []
for _, row in results_df.iterrows():
    if 'Gate' in row['best_model'] and 'Base' in row['best_model']:
        gate_vs_base.append(row['best_model'])

print(f"\n  • Gate models were best in {len([r for r in results if 'Gate' in r['best_model']])}/9 configurations")
print(f"  • Base models were best in {len([r for r in results if 'Base' in r['best_model']])}/9 configurations")
print(f"  • Full models were best in {len([r for r in results if 'Full' in r['best_model']])}/9 configurations")

print("\n" + "=" * 80)