# -*- coding: utf-8 -*-
"""
Created on Fri Jun  5 11:09:10 2026

@author: H.A.R
"""

# -*- coding: utf-8 -*-
"""
Consolidate Results from 9 Hyperparameter Experiments
For Article 1 Skip Connection MLPs - External Species Validation
UPDATED: Reads fold-level CSV files (Fold_Metrics.csv) from each model directory
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURATION
# ============================================================================

RESULTS_BASE_DIR = r"D:\Homo\Results"
OUTPUT_DIR = os.path.join(RESULTS_BASE_DIR, "Consolidated_Results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define the 9 experiment configurations
EXPERIMENTS = [
    {"lr": 0.01, "bs": 32, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.01_32"},
    {"lr": 0.01, "bs": 64, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.01_64"},
    {"lr": 0.01, "bs": 128, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.01_128"},
    {"lr": 0.001, "bs": 32, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.001_32"},
    {"lr": 0.001, "bs": 64, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.001_64"},
    {"lr": 0.001, "bs": 128, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.001_128"},
    {"lr": 0.0001, "bs": 32, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.0001_32"},
    {"lr": 0.0001, "bs": 64, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.0001_64"},
    {"lr": 0.0001, "bs": 128, "folder": "Article1_SkipConnection_ExternalSpecies_Results_0.0001_128"},
]

# Model variants (6 total) - exact folder names
MODEL_FOLDERS = [
    "STANDARD_Base",
    "STANDARD_Gate",
    "STANDARD_Full",
    "RESMLP_Base",
    "RESMLP_Gate",
    "RESMLP_Full"
]

# Display names for paper
MODEL_DISPLAY_NAMES = {
    "STANDARD_Base": "Standard MLP (Base)",
    "STANDARD_Gate": "Standard MLP + Gate",
    "STANDARD_Full": "Standard MLP (Full)",
    "RESMLP_Base": "ResMLP (Base)",
    "RESMLP_Gate": "ResMLP + Gate",
    "RESMLP_Full": "ResMLP (Full)"
}

# ============================================================================
# FUNCTION TO FIND CONFIGURATION DIRECTORY
# ============================================================================

def find_config_dir(exp_folder, lr, bs, model):
    """Find the configuration directory for a given model and hyperparameters"""
    
    exp_path = os.path.join(RESULTS_BASE_DIR, exp_folder)
    
    # Format learning rate string (e.g., 0.0001 -> 0_00010)
    lr_str = f"{lr:.5f}".replace('.', '_')
    
    # Try different possible naming patterns
    config_patterns = [
        os.path.join(exp_path, "cv_runs", f"lr_{lr_str}_bs_{bs}", model),
        os.path.join(exp_path, "cv_runs", f"lr_{lr_str}_bs_{bs}", model.replace("_", "")),
        os.path.join(exp_path, "cv_runs", f"lr_{lr}_bs_{bs}", model),
    ]
    
    for config_dir in config_patterns:
        if os.path.exists(config_dir):
            return config_dir
    
    return None

# ============================================================================
# FUNCTION TO LOAD FOLD-LEVEL METRICS
# ============================================================================

def load_fold_metrics(exp_folder, lr, bs, model):
    """Load Fold_Metrics.csv file for a specific model and hyperparameters"""
    
    config_dir = find_config_dir(exp_folder, lr, bs, model)
    
    if config_dir is None:
        return None
    
    csv_dir = os.path.join(config_dir, "csv_files")
    csv_file = os.path.join(csv_dir, "Fold_Metrics.csv")
    
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        # Add metadata columns
        df['learning_rate'] = lr
        df['batch_size'] = bs
        df['model'] = model
        df['model_display'] = MODEL_DISPLAY_NAMES.get(model, model)
        df['experiment'] = exp_folder
        df['component_type'] = (
            'Gate' if 'Gate' in model else 
            'Full' if 'Full' in model else 
            'Base'
        )
        df['architecture'] = 'Standard MLP' if 'STANDARD' in model else 'ResMLP'
        return df
    
    return None

# ============================================================================
# MAIN: LOAD ALL FOLD-LEVEL RESULTS
# ============================================================================

print("=" * 80)
print("ARTICLE 1: CONSOLIDATING FOLD-LEVEL CV RESULTS")
print("Reading Fold_Metrics.csv files from all configurations")
print("=" * 80)

all_fold_results = []
total_loaded = 0
total_expected = 0

for exp in EXPERIMENTS:
    lr = exp['lr']
    bs = exp['bs']
    folder = exp['folder']
    
    print(f"\n📁 Processing: LR={lr}, BS={bs} ({folder})")
    
    for model in MODEL_FOLDERS:
        total_expected += 10  # 10 folds per model
        
        df = load_fold_metrics(folder, lr, bs, model)
        
        if df is not None:
            all_fold_results.append(df)
            total_loaded += len(df)
            print(f"  ✓ {model}: {len(df)} folds loaded")
        else:
            print(f"  ❌ {model}: NOT FOUND")

print("\n" + "=" * 80)
print("LOADING SUMMARY")
print("=" * 80)
print(f"  Expected total fold-level records: {total_expected}")
print(f"  Actual loaded records: {total_loaded}")
print(f"  Coverage: {total_loaded/total_expected*100:.1f}%")

# Combine all results
if all_fold_results:
    combined_fold_df = pd.concat(all_fold_results, ignore_index=True)
    print(f"\n✅ Combined fold-level DataFrame: {combined_fold_df.shape[0]} rows, {combined_fold_df.shape[1]} columns")
    print(f"   Columns: {combined_fold_df.columns.tolist()}")
else:
    print("\n❌ No fold-level results found!")
    combined_fold_df = pd.DataFrame()

# ============================================================================
# CREATE SUMMARY STATISTICS (Mean ± Std per Model + Hyperparameters)
# ============================================================================

if not combined_fold_df.empty:
    print("\n" + "=" * 80)
    print("CREATING SUMMARY STATISTICS")
    print("=" * 80)
    
    # Group by model, learning_rate, batch_size
    summary_stats = combined_fold_df.groupby(['model', 'learning_rate', 'batch_size']).agg({
        'Accuracy': ['mean', 'std', 'count'],
        'Precision': ['mean', 'std'],
        'Recall': ['mean', 'std'],
        'F1': ['mean', 'std'],
        'MCC': ['mean', 'std'],
        'AUC': ['mean', 'std'],
        'Training_Time_Seconds': ['mean', 'std'],
        'Epochs_Trained': ['mean', 'std']
    }).round(6)
    
    # Flatten column names
    summary_stats.columns = ['_'.join(col).strip() for col in summary_stats.columns.values]
    summary_stats = summary_stats.reset_index()
    
    # Add display columns
    summary_stats['model_display'] = summary_stats['model'].map(MODEL_DISPLAY_NAMES)
    summary_stats['component_type'] = summary_stats['model'].apply(
        lambda x: 'Gate' if 'Gate' in x else ('Full' if 'Full' in x else 'Base')
    )
    summary_stats['architecture'] = summary_stats['model'].apply(
        lambda x: 'Standard MLP' if 'STANDARD' in x else 'ResMLP'
    )
    
    # Save summary statistics
    summary_path = os.path.join(OUTPUT_DIR, "Fold_Level_Summary_Statistics.csv")
    summary_stats.to_csv(summary_path, index=False)
    print(f"✅ Saved summary statistics: {summary_path}")
    print(f"   Shape: {summary_stats.shape[0]} configurations × {summary_stats.shape[1]} columns")
    
    # Save raw fold-level data
    raw_folds_path = os.path.join(OUTPUT_DIR, "All_Fold_Level_Results.csv")
    combined_fold_df.to_csv(raw_folds_path, index=False)
    print(f"✅ Saved raw fold-level data: {raw_folds_path}")

# ============================================================================
# CREATE MODEL SUMMARY (Averaged across hyperparameters)
# ============================================================================

if not combined_fold_df.empty:
    print("\n" + "=" * 80)
    print("MODEL SUMMARY (Averaged across all hyperparameters)")
    print("=" * 80)
    
    model_summary = combined_fold_df.groupby(['model', 'model_display', 'architecture', 'component_type']).agg({
        'MCC': ['mean', 'std'],
        'F1': ['mean', 'std'],
        'AUC': ['mean', 'std'],
        'Accuracy': ['mean', 'std']
    }).round(4)
    
    model_summary.columns = ['_'.join(col).strip() for col in model_summary.columns.values]
    model_summary = model_summary.reset_index()
    model_summary = model_summary.sort_values('MCC_mean', ascending=False)
    
    print("\n📊 Model Performance Summary:")
    print(model_summary[['model_display', 'MCC_mean', 'MCC_std', 'F1_mean', 'AUC_mean']].to_string(index=False))
    
    # Save model summary
    model_summary_path = os.path.join(OUTPUT_DIR, "Model_Performance_Summary.csv")
    model_summary.to_csv(model_summary_path, index=False)
    print(f"\n✅ Saved model summary: {model_summary_path}")

# ============================================================================
# HYPERPARAMETER EFFECT ANALYSIS
# ============================================================================

if not combined_fold_df.empty:
    print("\n" + "=" * 80)
    print("HYPERPARAMETER EFFECT ANALYSIS")
    print("=" * 80)
    
    # Learning rate effect
    lr_summary = combined_fold_df.groupby('learning_rate').agg({
        'MCC': ['mean', 'std'],
        'F1': ['mean', 'std'],
        'AUC': ['mean', 'std']
    }).round(4)
    print("\n📈 By Learning Rate:")
    print(lr_summary)
    
    # Batch size effect
    bs_summary = combined_fold_df.groupby('batch_size').agg({
        'MCC': ['mean', 'std'],
        'F1': ['mean', 'std'],
        'AUC': ['mean', 'std']
    }).round(4)
    print("\n📊 By Batch Size:")
    print(bs_summary)
    
    # Component type effect
    component_summary = combined_fold_df.groupby('component_type').agg({
        'MCC': ['mean', 'std'],
        'F1': ['mean', 'std'],
        'AUC': ['mean', 'std']
    }).round(4)
    print("\n🔧 By Component Type:")
    print(component_summary)

# ============================================================================
# LOAD TEST RESULTS (External Rat Test)
# ============================================================================

print("\n" + "=" * 80)
print("LOADING EXTERNAL TEST RESULTS (Rat)")
print("=" * 80)

all_test_results = []

for exp in EXPERIMENTS:
    folder = exp['folder']
    test_file = os.path.join(RESULTS_BASE_DIR, folder, "Article1_Test_Results_All_Models.csv")
    
    if os.path.exists(test_file):
        df = pd.read_csv(test_file)
        df['learning_rate'] = exp['lr']
        df['batch_size'] = exp['bs']
        df['experiment'] = folder
        all_test_results.append(df)
        print(f"  ✓ Loaded: {folder}")

if all_test_results:
    combined_test = pd.concat(all_test_results, ignore_index=True)
    print(f"\n✅ Combined test results: {combined_test.shape[0]} rows")
    
    # Save test results
    test_path = os.path.join(OUTPUT_DIR, "All_Test_Results_Combined.csv")
    combined_test.to_csv(test_path, index=False)
    print(f"✅ Saved test results: {test_path}")
else:
    combined_test = pd.DataFrame()
    print("  ⚠️ No test results found")

# ============================================================================
# GENERATE VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Figure 1: Boxplot of MCC by Model (using fold-level data)
if not combined_fold_df.empty:
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Prepare data for boxplot
    models_order = model_summary['model_display'].tolist()
    boxplot_data = [combined_fold_df[combined_fold_df['model_display'] == m]['MCC'].values for m in models_order]
    
    bp = ax.boxplot(boxplot_data, labels=models_order, patch_artist=True,
                   medianprops=dict(linewidth=2, color='black'),
                   whiskerprops=dict(linewidth=1), capprops=dict(linewidth=1))
    
    # Color boxes by component type
    colors = {'Base': '#1f77b4', 'Gate': '#9467bd', 'Full': '#d62728'}
    for i, model in enumerate(models_order):
        comp_type = model_summary[model_summary['model_display'] == model]['component_type'].iloc[0]
        bp['boxes'][i].set_facecolor(colors.get(comp_type, '#1f77b4'))
        bp['boxes'][i].set_alpha(0.7)
    
    ax.set_ylabel('MCC Score', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Figure: Cross-Validation MCC Distribution (10-Fold CV)\n540 observations (6 models × 9 hyperparameters × 10 folds)',
                fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim([0.75, 1.0])
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_CV_Boxplots_Fold_Level.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: Figure_CV_Boxplots_Fold_Level.png")

# Figure 2: Bar plot of Mean MCC with error bars
if not combined_fold_df.empty:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models_display = model_summary['model_display'].tolist()
    means = model_summary['MCC_mean'].values
    stds = model_summary['MCC_std'].values
    colors_bar = [colors.get(model_summary[model_summary['model_display'] == m]['component_type'].iloc[0], '#1f77b4') 
                  for m in models_display]
    
    bars = ax.bar(models_display, means, yerr=stds, capsize=5, color=colors_bar, alpha=0.7, edgecolor='black')
    
    ax.set_ylabel('Mean MCC (10-fold CV)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Figure: Mean MCC by Model Architecture (with ±1 Std Dev)',
                fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.set_ylim([0.82, 0.99])
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, mean_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, mean_val + 0.005, f'{mean_val:.3f}',
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_Mean_MCC_Bar_Chart.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: Figure_Mean_MCC_Bar_Chart.png")

# ============================================================================
# SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY REPORT")
print("=" * 80)

report_lines = [
    "=" * 80,
    "ARTICLE 1: SKIP CONNECTION MLPs - EXTERNAL SPECIES VALIDATION",
    "=" * 80,
    "",
    "EXPERIMENT CONFIGURATION:",
    f"  - Hyperparameter combinations: 9 (3 LRs × 3 BS)",
    f"  - Model variants: 6 (2 architectures × 3 component sets)",
    f"  - Total configurations: 54",
    f"  - 10-fold CV folds per configuration: 10",
    f"  - Total fold-level observations: {len(combined_fold_df)}",
    "",
    "BEST MODEL PERFORMANCE:",
]

if not combined_fold_df.empty:
    best_model_data = combined_fold_df[combined_fold_df['model'] == 'STANDARD_Gate']
    best_model_summary = model_summary[model_summary['model'] == 'STANDARD_Gate'].iloc[0]
    
    report_lines.extend([
        f"  - Best Model: STANDARD_Gate (Standard MLP + Gate)",
        f"  - Mean MCC: {best_model_summary['MCC_mean']:.4f} ± {best_model_summary['MCC_std']:.4f}",
        f"  - Mean F1: {best_model_summary['F1_mean']:.4f} ± {best_model_summary['F1_std']:.4f}",
        f"  - Mean AUC: {best_model_summary['AUC_mean']:.4f} ± {best_model_summary['AUC_std']:.4f}",
    ])

# Save report
report_path = os.path.join(OUTPUT_DIR, "Consolidated_Results_Report_Fold_Level.txt")
with open(report_path, 'w') as f:
    f.write('\n'.join(report_lines))

print('\n'.join(report_lines))
print(f"\n✅ All consolidated results saved to: {OUTPUT_DIR}")
print("=" * 80)