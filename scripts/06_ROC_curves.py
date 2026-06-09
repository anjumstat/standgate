# -*- coding: utf-8 -*-
"""
Generate REAL ROC Curves from actual predictions and true labels
ARTICLE 1: Skip Connection MLPs for Mammalian Enzyme Classification
External Species Validation Version
WITH ZOOMED VIEW FOR HIGH PERFORMANCE REGION
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import glob
import re

# =============================================
# CONFIGURATION
# =============================================

# Path to your Article 1 results (9 experiments)
RESULTS_BASE_DIR = r"D:\Homo\Results"

# Model variants (6 total) - using exact names from your output
methods = [
    'STANDARD_Base',
    'STANDARD_Gate', 
    'STANDARD_Full',
    'RESMLP_Base',
    'RESMLP_Gate',
    'RESMLP_Full'
]

# Display names for paper
method_display_names = {
    'STANDARD_Base': 'Standard MLP (Base)',
    'STANDARD_Gate': 'Standard MLP + Gate',
    'STANDARD_Full': 'Standard MLP (Full)',
    'RESMLP_Base': 'ResMLP (Base)',
    'RESMLP_Gate': 'ResMLP + Gate',
    'RESMLP_Full': 'ResMLP (Full)'
}

# Best configurations from your consolidated results (based on CV MCC)
best_configs = {
    'STANDARD_Gate': {'lr': 0.0001, 'bs': 128},
    'RESMLP_Gate': {'lr': 0.0001, 'bs': 32},
    'RESMLP_Base': {'lr': 0.0001, 'bs': 32},
    'STANDARD_Base': {'lr': 0.0001, 'bs': 32},
    'STANDARD_Full': {'lr': 0.0001, 'bs': 128},
    'RESMLP_Full': {'lr': 0.001, 'bs': 128},
}

# Colors for methods
method_colors = {
    'Standard MLP (Base)': '#1f77b4',      # Blue
    'Standard MLP + Gate': '#9467bd',      # Purple (best model)
    'Standard MLP (Full)': '#d62728',      # Red
    'ResMLP (Base)': '#2ca02c',            # Green
    'ResMLP + Gate': '#ff7f0e',            # Orange
    'ResMLP (Full)': '#8c564b'             # Brown
}

# Line styles: solid for better models, dashed for others
method_linestyles = {
    'Standard MLP (Base)': '--',
    'Standard MLP + Gate': '-',      # Best model - solid
    'Standard MLP (Full)': ':',
    'ResMLP (Base)': '--',
    'ResMLP + Gate': '-',            # Good model - solid
    'ResMLP (Full)': ':'
}

# =============================================
# FONT SETTINGS (Increased by 3 points and bold)
# =============================================

plt.rcParams.update({
    'font.size': 14,           # +3 from 11
    'font.weight': 'bold',
    'axes.labelsize': 15,      # +3 from 12
    'axes.labelweight': 'bold',
    'axes.titlesize': 17,      # +3 from 14
    'axes.titleweight': 'bold',
    'legend.fontsize': 13,     # +3 from 10
    'xtick.labelsize': 13,     # +3 from 10
    'ytick.labelsize': 13,     # +3 from 10
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

# =============================================
# FUNCTIONS
# =============================================

def find_experiment_folder(lr, bs):
    """Find the experiment folder for given LR and BS"""
    folder_name = f"Article1_SkipConnection_ExternalSpecies_Results_{lr}_{bs}"
    # Handle different float string representations
    lr_str = f"{lr:.4f}".replace('.', '_')
    alt_folder = f"Article1_SkipConnection_ExternalSpecies_Results_{lr_str}_{bs}"
    
    candidate = os.path.join(RESULTS_BASE_DIR, folder_name)
    if os.path.exists(candidate):
        return candidate
    candidate2 = os.path.join(RESULTS_BASE_DIR, alt_folder)
    if os.path.exists(candidate2):
        return candidate2
    return None

def load_roc_data_from_test(method, lr, bs):
    """
    Load predictions from independent test set (Rat)
    For Article 1, we use the final test predictions from all_models_independent_test
    """
    
    exp_folder = find_experiment_folder(lr, bs)
    if not exp_folder:
        print(f"      ⚠️ Experiment folder not found for LR={lr}, BS={bs}")
        return None, None, None
    
    # Path to all-models test results
    test_dir = os.path.join(exp_folder, "all_models_independent_test")
    
    if not os.path.exists(test_dir):
        print(f"      ⚠️ Test directory not found: {test_dir}")
        return None, None, None
    
    # Find the specific method folder
    lr_str = f"{lr:.5f}".replace('.', '_')
    method_folder_name = f"{method}_lr_{lr_str}_bs_{bs}"
    method_dir = os.path.join(test_dir, method_folder_name)
    
    if not os.path.exists(method_dir):
        # Try alternative naming
        lr_str_alt = f"{lr}".replace('.', '_')
        method_folder_name_alt = f"{method}_lr_{lr_str_alt}_bs_{bs}"
        method_dir = os.path.join(test_dir, method_folder_name_alt)
    
    if not os.path.exists(method_dir):
        # Try without lr in folder name
        method_folder_name_simple = f"{method}_bs_{bs}"
        method_dir = os.path.join(test_dir, method_folder_name_simple)
    
    if os.path.exists(method_dir):
        npy_dir = os.path.join(method_dir, "npy_files")
        if os.path.exists(npy_dir):
            # Load test predictions
            pred_file = os.path.join(npy_dir, "test_predictions.npy")
            labels_file = os.path.join(npy_dir, "test_true_labels.npy")
            
            if os.path.exists(pred_file) and os.path.exists(labels_file):
                pred = np.load(pred_file)
                labels = np.load(labels_file)
                
                # Get probability for class 1 (Enzyme)
                if pred.ndim == 2 and pred.shape[1] == 2:
                    probs = pred[:, 1]
                else:
                    probs = pred
                
                fpr, tpr, _ = roc_curve(labels, probs)
                roc_auc = auc(fpr, tpr)
                print(f"      ✅ Loaded test set: {len(probs)} samples, AUC={roc_auc:.4f}")
                return fpr, tpr, roc_auc
    
    print(f"      ⚠️ No test data found for {method} (LR={lr}, BS={bs})")
    return None, None, None

def load_roc_data_from_cv(method, lr, bs):
    """
    Alternative: Load predictions from CV folds (all Human+Mouse data)
    This gives more data points but may overestimate performance
    """
    
    exp_folder = find_experiment_folder(lr, bs)
    if not exp_folder:
        return None, None, None
    
    cv_dir = os.path.join(exp_folder, "cv_runs")
    
    if not os.path.exists(cv_dir):
        return None, None, None
    
    # Find the config folder
    lr_str = f"{lr:.5f}".replace('.', '_')
    config_pattern = f"lr_{lr_str}_bs_{bs}"
    config_dir = os.path.join(cv_dir, config_pattern, method)
    
    if not os.path.exists(config_dir):
        lr_str_alt = f"{lr}".replace('.', '_')
        config_pattern_alt = f"lr_{lr_str_alt}_bs_{bs}"
        config_dir = os.path.join(cv_dir, config_pattern_alt, method)
    
    if not os.path.exists(config_dir):
        return None, None, None
    
    npy_dir = os.path.join(config_dir, "npy_files")
    if not os.path.exists(npy_dir):
        return None, None, None
    
    all_probs = []
    all_labels = []
    
    for fold in range(1, 11):
        pred_file = os.path.join(npy_dir, f"fold{fold}_predictions.npy")
        labels_file = os.path.join(npy_dir, f"fold{fold}_true_labels.npy")
        
        if os.path.exists(pred_file) and os.path.exists(labels_file):
            pred = np.load(pred_file)
            labels = np.load(labels_file)
            
            if pred.ndim == 2 and pred.shape[1] == 2:
                probs = pred[:, 1]
            else:
                probs = pred
            
            all_probs.extend(probs)
            all_labels.extend(labels)
    
    if len(all_probs) > 0:
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        roc_auc = auc(fpr, tpr)
        print(f"      ✅ Loaded CV folds: {len(all_probs)} samples, AUC={roc_auc:.4f}")
        return fpr, tpr, roc_auc
    
    return None, None, None

# =============================================
# MAIN: GENERATE ZOOMED ROC CURVES
# =============================================

print("\n" + "="*60)
print("ARTICLE 1: Skip Connection MLPs - ZOOMED ROC Curves")
print("External Species Validation (Train: Human+Mouse, Test: Rat)")
print("="*60)

# Set to True for external test set, False for CV data
USE_TEST_SET = True

output_dir = r"D:\Homo\Results\Article1_ROC_Curves_Zoomed1"
png_dir = os.path.join(output_dir, "PNG")
tiff_dir = os.path.join(output_dir, "TIFF")
os.makedirs(png_dir, exist_ok=True)
os.makedirs(tiff_dir, exist_ok=True)

data_source = "Rat External Test Set" if USE_TEST_SET else "Human+Mouse CV Set"

# =============================================
# FIGURE 2: Zoomed ROC - All 6 Models (Side by Side)
# Renamed to Figure 2A and 2B
# =============================================

# =============================================
# FIGURE 2: Zoomed ROC - All 6 Models (Side by Side)
# Figure 2A and 2B
# =============================================

print("\n" + "="*60)
print("Generating Figure 2: All Models Comparison (Full + Zoomed)")
print("="*60)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left subplot: Full ROC (0-1 range) - Figure 2A
ax_full = axes[0]
# Right subplot: Zoomed ROC (0-0.2 FPR, 0.8-1.0 TPR) - Figure 2B
ax_zoom = axes[1]

loaded_methods = []
auc_values = {}

for method in methods:
    config = best_configs.get(method, {'lr': 0.001, 'bs': 64})
    display_name = method_display_names.get(method, method)
    
    print(f"\n  Loading {display_name} (LR={config['lr']}, BS={config['bs']})...")
    
    if USE_TEST_SET:
        fpr, tpr, roc_auc = load_roc_data_from_test(method, config['lr'], config['bs'])
    else:
        fpr, tpr, roc_auc = load_roc_data_from_cv(method, config['lr'], config['bs'])
    
    color = method_colors.get(display_name, '#1f77b4')
    linestyle = method_linestyles.get(display_name, '-')
    
    # Highlight best model with thicker line
    if method == 'STANDARD_Gate':
        linewidth = 3.5
        zorder = 10
    elif method == 'RESMLP_Gate':
        linewidth = 3
        zorder = 9
    else:
        linewidth = 2.5
        zorder = 5
    
    if fpr is not None:
        # Full ROC - Figure 2A
        ax_full.plot(fpr, tpr, linewidth=linewidth, 
                    color=color, linestyle=linestyle, zorder=zorder,
                    label=f'{display_name} (AUC = {roc_auc:.4f})')
        
        # Zoomed ROC - Figure 2B
        ax_zoom.plot(fpr, tpr, linewidth=linewidth, 
                    color=color, linestyle=linestyle, zorder=zorder,
                    label=f'{display_name}')
        
        loaded_methods.append(method)
        auc_values[display_name] = roc_auc
        print(f"  ✅ {display_name}: AUC = {roc_auc:.4f}")
    else:
        print(f"  ⚠️ {display_name}: No ROC data found")

# =============================================
# Format Full ROC - Figure 2A
# =============================================

# Diagonal line (random classifier)
ax_full.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5, label='Random (AUC = 0.5)', zorder=1)

ax_full.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=15, fontweight='bold')
ax_full.set_ylabel('True Positive Rate (Sensitivity)', fontsize=15, fontweight='bold')
ax_full.set_title('Figure 2A. Full ROC Curves', fontsize=17, fontweight='bold', pad=15)
ax_full.grid(True, alpha=0.3, linestyle='--')
ax_full.set_xlim([-0.02, 1.02])
ax_full.set_ylim([-0.02, 1.02])
ax_full.set_aspect('equal')

# LEGEND FOR FIGURE 2A - BOTTOM RIGHT, ONE COLUMN
ax_full.legend(loc='lower right', fontsize=9, ncol=1, framealpha=0.95, fancybox=True)

# =============================================
# Format Zoomed ROC - Figure 2B
# =============================================

# Set zoom limits
ax_zoom.set_xlim([0, 0.15])
ax_zoom.set_ylim([0.92, 1.005])

ax_zoom.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=15, fontweight='bold')
ax_zoom.set_ylabel('True Positive Rate (Sensitivity)', fontsize=15, fontweight='bold')
ax_zoom.set_title('Figure 2B. Zoomed View - High Performance Region', fontsize=17, fontweight='bold', pad=15)
ax_zoom.grid(True, alpha=0.3, linestyle='--')

# Add reference lines
ax_zoom.axhline(y=0.99, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
ax_zoom.axvline(x=0.01, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
ax_zoom.axhline(y=0.95, color='gray', linestyle=':', alpha=0.3, linewidth=1)
ax_zoom.axvline(x=0.05, color='gray', linestyle=':', alpha=0.3, linewidth=1)

# TEXT AT TOP-LEFT (above curves)
ax_zoom.text(0.001, 1.002, 'Near-Perfect Classification Region', 
             fontsize=11, ha='left', va='top', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

# Add subtle background shading for high-performance region
ax_zoom.axhspan(0.99, 1.005, xmin=0, xmax=0.01, alpha=0.1, color='green')

# LEGEND FOR FIGURE 2B - BOTTOM RIGHT, ONE COLUMN
ax_zoom.legend(loc='lower right', fontsize=9, ncol=1, framealpha=0.95)

# Main title
plt.suptitle(f'Skip Connection MLPs: ROC Curves on {data_source}\nHuman/Mouse Training → Rat Testing', 
             fontsize=18, fontweight='bold', y=1.02)

plt.tight_layout()

# Save Figure 2
suffix = "Test_Set" if USE_TEST_SET else "CV_Set"
png_path = os.path.join(png_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.png")
tiff_path = os.path.join(tiff_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.tiff")
pdf_path = os.path.join(output_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.pdf")

fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(tiff_path, dpi=300, bbox_inches='tight', facecolor='white', 
            format='tiff', pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')

print(f"\n✅ Saved Figure 2: {png_path}")
print(f"✅ Saved Figure 2: {tiff_path}")
print(f"✅ Saved Figure 2: {pdf_path}")

plt.close(fig)

# Save Figure 2
suffix = "Test_Set" if USE_TEST_SET else "CV_Set"
png_path = os.path.join(png_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.png")
tiff_path = os.path.join(tiff_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.tiff")
pdf_path = os.path.join(output_dir, f"Article2_ROC_Curves_Zoomed_All_Models_{suffix}.pdf")

fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(tiff_path, dpi=300, bbox_inches='tight', facecolor='white', 
            format='tiff', pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')

print(f"\n✅ Saved Figure 2: {png_path}")
print(f"✅ Saved Figure 2: {tiff_path}")
print(f"✅ Saved Figure 2: {pdf_path}")

plt.close(fig)

# =============================================
# FIGURE 3: Best Models Only (STANDARD_Gate vs Baseline)
# Renamed to Figure 3A and 3B
# =============================================

print("\n" + "="*60)
print("Generating Figure 3: Best Models Comparison (Full + Zoomed)")
print("="*60)

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

ax_full2 = axes2[0]
ax_zoom2 = axes2[1]

# Best models to highlight
best_models = [
    ('STANDARD_Gate', 'Standard MLP + Gate (Best)', '#9467bd', '-', 3.5),
    ('RESMLP_Gate', 'ResMLP + Gate', '#ff7f0e', '-', 3),
    ('STANDARD_Base', 'Standard MLP (Baseline)', '#1f77b4', '--', 2.5),
]

for method, display_name, color, linestyle, linewidth in best_models:
    config = best_configs.get(method, {'lr': 0.001, 'bs': 64})
    print(f"\n  Loading {display_name} (LR={config['lr']}, BS={config['bs']})...")
    
    if USE_TEST_SET:
        fpr, tpr, roc_auc = load_roc_data_from_test(method, config['lr'], config['bs'])
    else:
        fpr, tpr, roc_auc = load_roc_data_from_cv(method, config['lr'], config['bs'])
    
    if fpr is not None:
        ax_full2.plot(fpr, tpr, linewidth=linewidth, 
                     color=color, linestyle=linestyle,
                     label=f'{display_name} (AUC = {roc_auc:.4f})')
        
        ax_zoom2.plot(fpr, tpr, linewidth=linewidth, 
                     color=color, linestyle=linestyle)
        
        print(f"  ✅ {display_name}: AUC = {roc_auc:.4f}")

# Diagonal line
ax_full2.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5, label='Random (AUC = 0.5)')

ax_full2.set_xlabel('False Positive Rate', fontsize=15, fontweight='bold')
ax_full2.set_ylabel('True Positive Rate', fontsize=15, fontweight='bold')
ax_full2.set_title('Figure 3A. Full ROC Curves', fontsize=17, fontweight='bold')
ax_full2.legend(loc='lower right', fontsize=12)
ax_full2.grid(True, alpha=0.3)
ax_full2.set_xlim([-0.02, 1.02])
ax_full2.set_ylim([-0.02, 1.02])
ax_full2.set_aspect('equal')

# Zoomed view
ax_zoom2.set_xlim([0, 0.10])
ax_zoom2.set_ylim([0.96, 1.005])
ax_zoom2.set_xlabel('False Positive Rate', fontsize=15, fontweight='bold')
ax_zoom2.set_ylabel('True Positive Rate', fontsize=15, fontweight='bold')
ax_zoom2.set_title('Figure 3B. Zoomed View - High Performance Region', fontsize=17, fontweight='bold')
ax_zoom2.grid(True, alpha=0.3, linestyle='--')

# Add reference lines
ax_zoom2.axhline(y=0.99, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
ax_zoom2.axvline(x=0.01, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)

plt.suptitle(f'Best Skip Connection Models on {data_source}', 
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()

# Save Figure 3
png_path2 = os.path.join(png_dir, f"Article3_ROC_Curves_Zoomed_Best_Models_{suffix}.png")
tiff_path2 = os.path.join(tiff_dir, f"Article3_ROC_Curves_Zoomed_Best_Models_{suffix}.tiff")
pdf_path2 = os.path.join(output_dir, f"Article3_ROC_Curves_Zoomed_Best_Models_{suffix}.pdf")

fig2.savefig(png_path2, dpi=300, bbox_inches='tight', facecolor='white')
fig2.savefig(tiff_path2, dpi=300, bbox_inches='tight', facecolor='white', 
            format='tiff', pil_kwargs={"compression": "tiff_lzw"})
fig2.savefig(pdf_path2, bbox_inches='tight', facecolor='white')

print(f"\n✅ Saved Figure 3: {png_path2}")

plt.close(fig2)

# =============================================
# FIGURE 4: Component Comparison (Gate effect)
# Renamed to Figure 4A and 4B
# =============================================

print("\n" + "="*60)
print("Generating Figure 4: Gate Mechanism Effect (Zoomed)")
print("="*60)

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))

# Standard MLP variants
standard_variants = [
    ('STANDARD_Base', 'Standard MLP (Base)', '#1f77b4', '--'),
    ('STANDARD_Gate', 'Standard MLP + Gate', '#9467bd', '-'),
    ('STANDARD_Full', 'Standard MLP (Full)', '#d62728', ':'),
]

# ResMLP variants
resmlp_variants = [
    ('RESMLP_Base', 'ResMLP (Base)', '#2ca02c', '--'),
    ('RESMLP_Gate', 'ResMLP + Gate', '#ff7f0e', '-'),
    ('RESMLP_Full', 'ResMLP (Full)', '#8c564b', ':'),
]

# Plot Standard MLP variants
for method, display_name, color, linestyle in standard_variants:
    config = best_configs.get(method, {'lr': 0.001, 'bs': 64})
    
    if USE_TEST_SET:
        fpr, tpr, roc_auc = load_roc_data_from_test(method, config['lr'], config['bs'])
    else:
        fpr, tpr, roc_auc = load_roc_data_from_cv(method, config['lr'], config['bs'])
    
    if fpr is not None:
        linewidth = 3.5 if 'Gate' in display_name else 2.5
        axes3[0].plot(fpr, tpr, linewidth=linewidth, color=color, linestyle=linestyle,
                     label=f'{display_name} (AUC = {roc_auc:.4f})')

# Plot ResMLP variants
for method, display_name, color, linestyle in resmlp_variants:
    config = best_configs.get(method, {'lr': 0.001, 'bs': 64})
    
    if USE_TEST_SET:
        fpr, tpr, roc_auc = load_roc_data_from_test(method, config['lr'], config['bs'])
    else:
        fpr, tpr, roc_auc = load_roc_data_from_cv(method, config['lr'], config['bs'])
    
    if fpr is not None:
        linewidth = 3.5 if 'Gate' in display_name else 2.5
        axes3[1].plot(fpr, tpr, linewidth=linewidth, color=color, linestyle=linestyle,
                     label=f'{display_name} (AUC = {roc_auc:.4f})')

# Format both subplots
for ax in axes3:
    ax.set_xlim([0, 0.10])
    ax.set_ylim([0.96, 1.005])
    ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axhline(y=0.99, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
    ax.axvline(x=0.01, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)

axes3[0].set_title('Figure 3A. Standard MLP Architecture', fontsize=15, fontweight='bold')
axes3[1].set_title('Figure 3B. ResMLP Architecture (Skip Connections)', fontsize=15, fontweight='bold')
axes3[0].legend(loc='lower right', fontsize=11)
axes3[1].legend(loc='lower right', fontsize=11)

plt.suptitle(f'Effect of Gate Mechanism on ROC Performance\n{data_source}', 
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()

# Save Figure 4
png_path3 = os.path.join(png_dir, f"Article4_ROC_Curves_Zoomed_Gate_Effect_{suffix}.png")
tiff_path3 = os.path.join(tiff_dir, f"Article4_ROC_Curves_Zoomed_Gate_Effect_{suffix}.tiff")
pdf_path3 = os.path.join(output_dir, f"Article4_ROC_Curves_Zoomed_Gate_Effect_{suffix}.pdf")

fig3.savefig(png_path3, dpi=300, bbox_inches='tight', facecolor='white')
fig3.savefig(tiff_path3, dpi=300, bbox_inches='tight', facecolor='white', 
            format='tiff', pil_kwargs={"compression": "tiff_lzw"})
fig3.savefig(pdf_path3, bbox_inches='tight', facecolor='white')

print(f"\n✅ Saved Figure 4: {png_path3}")

plt.close(fig3)

# =============================================
# SUMMARY
# =============================================

print("\n" + "="*60)
print("✅ ARTICLE 1 ZOOMED ROC CURVE GENERATION COMPLETE!")
print("="*60)
print(f"📁 Output directory: {output_dir}")
print(f"📊 Data source: {data_source}")
print("="*60)

# Print AUC summary table
print("\n📊 AUC Summary Table:")
print("-" * 55)
print(f"{'Model':<28} {'AUC':<10} {'Rank':<6}")
print("-" * 55)

sorted_auc = sorted(auc_values.items(), key=lambda x: x[1], reverse=True)
for rank, (model, auc_val) in enumerate(sorted_auc, 1):
    print(f"{model:<28} {auc_val:.4f}      #{rank}")

print("-" * 55)

print(f"\n🎯 Best Model: {sorted_auc[0][0]} (AUC = {sorted_auc[0][1]:.4f})")
print("="*60)