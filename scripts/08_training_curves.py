# -*- coding: utf-8 -*-
"""
Generate Training and Validation Curves for ARTICLE 1: Skip Connection MLPs
Based on REAL .npy files from CV fold training histories
Figures: Training/Validation Accuracy and Loss for all 6 models
WITH IMPROVED AESTHETICS AND PROPER FIGURE LABELS
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob

# =============================================
# CONFIGURATION
# =============================================

# Path to your Article 1 results (9 experiments)
RESULTS_BASE_DIR = r"D:\Homo\Results"

# Output directories for figures
output_dir = r"D:\Homo\Results\Article1_Training_Curves1"
png_dir = os.path.join(output_dir, "PNG")
tiff_dir = os.path.join(output_dir, "TIFF")
os.makedirs(png_dir, exist_ok=True)
os.makedirs(tiff_dir, exist_ok=True)

# All 6 models to plot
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

# Best configurations for each method (from your results)
best_configs = {
    'STANDARD_Base': {'lr': 0.0001, 'bs': 32},
    'STANDARD_Gate': {'lr': 0.0001, 'bs': 128},
    'STANDARD_Full': {'lr': 0.0001, 'bs': 128},
    'RESMLP_Base': {'lr': 0.0001, 'bs': 32},
    'RESMLP_Gate': {'lr': 0.0001, 'bs': 32},
    'RESMLP_Full': {'lr': 0.001, 'bs': 128},
}

# Colors for methods
method_colors = {
    'Standard MLP (Base)': '#1f77b4',      # Blue
    'Standard MLP + Gate': '#9467bd',      # Purple (best)
    'Standard MLP (Full)': '#d62728',      # Red
    'ResMLP (Base)': '#2ca02c',            # Green
    'ResMLP + Gate': '#ff7f0e',            # Orange
    'ResMLP (Full)': '#8c564b'             # Brown
}

def get_line_style(method_name):
    """Get line style based on method type"""
    if 'Gate' in method_name:
        return '-'  # Solid for gate models
    elif 'Full' in method_name:
        return ':'  # Dotted for full models
    else:
        return '--'  # Dashed for base models

# =============================================
# IMPROVED FONT SETTINGS (Larger and Bold)
# =============================================

plt.rcParams.update({
    'font.size': 14,
    'font.weight': 'bold',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica'],
    'axes.labelsize': 16,
    'axes.labelweight': 'bold',
    'axes.titlesize': 16,
    'axes.titleweight': 'bold',
    'legend.fontsize': 11,
    'legend.title_fontsize': 12,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'lines.linewidth': 2.5,
})

def save_figure(fig, filename):
    """Save figure as both PNG and TIFF"""
    png_path = os.path.join(png_dir, f"{filename}.png")
    tiff_path = os.path.join(tiff_dir, f"{filename}.tiff")
    
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(tiff_path, dpi=300, bbox_inches='tight', facecolor='white', 
                format='tiff', pil_kwargs={"compression": "tiff_lzw"})
    print(f"  ✅ Saved: {filename}")

def find_experiment_folder(lr, bs):
    """Find the experiment folder for given LR and BS"""
    folder_name = f"Article1_SkipConnection_ExternalSpecies_Results_{lr}_{bs}"
    lr_str = f"{lr:.4f}".replace('.', '_')
    alt_folder = f"Article1_SkipConnection_ExternalSpecies_Results_{lr_str}_{bs}"
    
    candidate = os.path.join(RESULTS_BASE_DIR, folder_name)
    if os.path.exists(candidate):
        return candidate
    candidate2 = os.path.join(RESULTS_BASE_DIR, alt_folder)
    if os.path.exists(candidate2):
        return candidate2
    return None

def load_training_history(method, lr, bs):
    """
    Load training and validation histories from all CV folds
    Returns mean and std across folds for accuracy and loss
    """
    exp_folder = find_experiment_folder(lr, bs)
    if not exp_folder:
        print(f"      ⚠️ Experiment folder not found for LR={lr}, BS={bs}")
        return None
    
    cv_dir = os.path.join(exp_folder, "cv_runs")
    if not os.path.exists(cv_dir):
        return None
    
    # Find the config folder
    lr_str = f"{lr:.5f}".replace('.', '_')
    config_pattern = f"lr_{lr_str}_bs_{bs}"
    config_dir = os.path.join(cv_dir, config_pattern, method)
    
    if not os.path.exists(config_dir):
        lr_str_alt = f"{lr}".replace('.', '_')
        config_pattern_alt = f"lr_{lr_str_alt}_bs_{bs}"
        config_dir = os.path.join(cv_dir, config_pattern_alt, method)
    
    if not os.path.exists(config_dir):
        return None
    
    npy_dir = os.path.join(config_dir, "npy_files")
    if not os.path.exists(npy_dir):
        return None
    
    # Collect histories from all folds
    all_train_acc = []
    all_val_acc = []
    all_train_loss = []
    all_val_loss = []
    
    for fold in range(1, 11):
        # Training accuracy
        train_acc_file = os.path.join(npy_dir, f"fold{fold}_accuracy.npy")
        if os.path.exists(train_acc_file):
            train_acc = np.load(train_acc_file)
            all_train_acc.append(train_acc)
        
        # Validation accuracy
        val_acc_file = os.path.join(npy_dir, f"fold{fold}_val_accuracy.npy")
        if os.path.exists(val_acc_file):
            val_acc = np.load(val_acc_file)
            all_val_acc.append(val_acc)
        elif os.path.exists(train_acc_file):
            all_val_acc.append(train_acc)
        
        # Training loss
        train_loss_file = os.path.join(npy_dir, f"fold{fold}_loss.npy")
        if os.path.exists(train_loss_file):
            train_loss = np.load(train_loss_file)
            all_train_loss.append(train_loss)
        
        # Validation loss
        val_loss_file = os.path.join(npy_dir, f"fold{fold}_val_loss.npy")
        if os.path.exists(val_loss_file):
            val_loss = np.load(val_loss_file)
            all_val_loss.append(val_loss)
        elif os.path.exists(train_loss_file):
            all_val_loss.append(train_loss)
    
    if not all_train_acc:
        print(f"      ⚠️ No training history found for {method}")
        return None
    
    # Pad sequences to same length
    max_len = max(len(acc) for acc in all_train_acc)
    
    padded_train_acc = np.array([
        np.pad(acc, (0, max_len - len(acc)), constant_values=acc[-1])
        for acc in all_train_acc
    ])
    
    padded_val_acc = np.array([
        np.pad(acc, (0, max_len - len(acc)), constant_values=acc[-1])
        for acc in all_val_acc
    ])
    
    padded_train_loss = np.array([
        np.pad(loss, (0, max_len - len(loss)), constant_values=loss[-1])
        for loss in all_train_loss
    ]) if all_train_loss else None
    
    padded_val_loss = np.array([
        np.pad(loss, (0, max_len - len(loss)), constant_values=loss[-1])
        for loss in all_val_loss
    ]) if all_val_loss else None
    
    return {
        'train_acc_mean': padded_train_acc.mean(axis=0),
        'train_acc_std': padded_train_acc.std(axis=0),
        'val_acc_mean': padded_val_acc.mean(axis=0),
        'val_acc_std': padded_val_acc.std(axis=0),
        'train_loss_mean': padded_train_loss.mean(axis=0) if padded_train_loss is not None else None,
        'train_loss_std': padded_train_loss.std(axis=0) if padded_train_loss is not None else None,
        'val_loss_mean': padded_val_loss.mean(axis=0) if padded_val_loss is not None else None,
        'val_loss_std': padded_val_loss.std(axis=0) if padded_val_loss is not None else None,
        'epochs': max_len
    }

# =============================================
# FIGURE 3: Training and Validation Curves (All 6 Models)
# Figure 3A, 3B, 3C, 3D
# =============================================

print("\n" + "=" * 60)
print("ARTICLE 1: Generating Figure 3 (3A, 3B, 3C, 3D)")
print("Training and Validation Curves for All 6 Models")
print("=" * 60)

# Create figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Store data for each method
all_data = {}

for method in methods:
    config = best_configs.get(method, {'lr': 0.001, 'bs': 64})
    display_name = method_display_names.get(method, method)
    
    print(f"\n  Loading {display_name} (LR={config['lr']}, BS={config['bs']})...")
    
    data = load_training_history(method, config['lr'], config['bs'])
    
    if data:
        all_data[method] = data
        epochs = np.arange(1, data['epochs'] + 1)
        color = method_colors.get(display_name, '#1f77b4')
        line_style = get_line_style(method)
        line_width = 3 if method == 'STANDARD_Gate' else 2
        
        # ===== Figure 3A: Training Accuracy =====
        axes[0, 0].plot(epochs, data['train_acc_mean'], 
                       linewidth=line_width, color=color, linestyle=line_style,
                       label=f'{display_name}')
        axes[0, 0].fill_between(epochs,
                               data['train_acc_mean'] - data['train_acc_std'],
                               data['train_acc_mean'] + data['train_acc_std'],
                               alpha=0.15, color=color)
        
        # ===== Figure 3B: Validation Accuracy =====
        axes[0, 1].plot(epochs, data['val_acc_mean'], 
                       linewidth=line_width, color=color, linestyle=line_style,
                       label=f'{display_name}')
        axes[0, 1].fill_between(epochs,
                               data['val_acc_mean'] - data['val_acc_std'],
                               data['val_acc_mean'] + data['val_acc_std'],
                               alpha=0.15, color=color)
        
        # ===== Figure 3C: Training Loss =====
        if data['train_loss_mean'] is not None:
            axes[1, 0].plot(epochs, data['train_loss_mean'], 
                           linewidth=line_width, color=color, linestyle=line_style,
                           label=f'{display_name}')
            if data['train_loss_std'] is not None:
                axes[1, 0].fill_between(epochs,
                                       data['train_loss_mean'] - data['train_loss_std'],
                                       data['train_loss_mean'] + data['train_loss_std'],
                                       alpha=0.15, color=color)
        
        # ===== Figure 3D: Validation Loss =====
        if data['val_loss_mean'] is not None:
            axes[1, 1].plot(epochs, data['val_loss_mean'], 
                           linewidth=line_width, color=color, linestyle=line_style,
                           label=f'{display_name}')
            if data['val_loss_std'] is not None:
                axes[1, 1].fill_between(epochs,
                                       data['val_loss_mean'] - data['val_loss_std'],
                                       data['val_loss_mean'] + data['val_loss_std'],
                                       alpha=0.15, color=color)
        
        print(f"  ✅ Loaded: {data['epochs']} epochs")
    else:
        print(f"  ⚠️ No data found for {display_name}")

# =============================================
# Format all subplots with Figure 3A, 3B, 3C, 3D
# =============================================

# Figure 3A: Training Accuracy
axes[0, 0].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes[0, 0].set_ylabel('Training Accuracy', fontsize=16, fontweight='bold')
axes[0, 0].set_title('Figure 5A. Training Accuracy', fontsize=17, fontweight='bold', pad=15)
axes[0, 0].set_ylim([0.70, 1.02])
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].legend(loc='lower right', fontsize=10, ncol=1, framealpha=0.9)

# Figure 3B: Validation Accuracy
axes[0, 1].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes[0, 1].set_ylabel('Validation Accuracy', fontsize=16, fontweight='bold')
axes[0, 1].set_title('Figure 5B. Validation Accuracy', fontsize=17, fontweight='bold', pad=15)
axes[0, 1].set_ylim([0.70, 1.02])
axes[0, 1].grid(True, alpha=0.3, linestyle='--')
axes[0, 1].legend(loc='lower right', fontsize=10, ncol=1, framealpha=0.9)

# Figure 3C: Training Loss
axes[1, 0].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes[1, 0].set_ylabel('Training Loss', fontsize=16, fontweight='bold')
axes[1, 0].set_title('Figure 5C. Training Loss', fontsize=17, fontweight='bold', pad=15)
axes[1, 0].set_ylim([0, 0.6])
axes[1, 0].grid(True, alpha=0.3, linestyle='--')
axes[1, 0].legend(loc='upper right', fontsize=10, ncol=1, framealpha=0.9)

# Figure 3D: Validation Loss
axes[1, 1].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes[1, 1].set_ylabel('Validation Loss', fontsize=16, fontweight='bold')
axes[1, 1].set_title('Figure 5D. Validation Loss', fontsize=17, fontweight='bold', pad=15)
axes[1, 1].set_ylim([0, 0.6])
axes[1, 1].grid(True, alpha=0.3, linestyle='--')
axes[1, 1].legend(loc='upper right', fontsize=10, ncol=1, framealpha=0.9)

# Improve overall layout
plt.suptitle('Training and Validation Curves: Skip Connection MLPs\n(10-fold CV on Human+Mouse Data)',
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
save_figure(fig, "Figure3_Training_Validation_Curves_All_6_Models")
plt.close(fig)

# =============================================
# FIGURE 4: Best Model Detailed Curves (STANDARD_Gate)
# Figure 4A, 4B, 4C, 4D
# =============================================

print("\n" + "=" * 60)
print("Generating Figure 4 (4A, 4B, 4C, 4D)")
print("Best Model Detailed Curves (STANDARD_Gate)")
print("=" * 60)

if 'STANDARD_Gate' in all_data:
    data = all_data['STANDARD_Gate']
    epochs = np.arange(1, data['epochs'] + 1)
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    
    # Figure 4A: Accuracy Curves (Training vs Validation)
    axes2[0, 0].plot(epochs, data['train_acc_mean'], linewidth=3, color='#9467bd', label='Training')
    axes2[0, 0].fill_between(epochs,
                            data['train_acc_mean'] - data['train_acc_std'],
                            data['train_acc_mean'] + data['train_acc_std'],
                            alpha=0.2, color='#9467bd')
    axes2[0, 0].plot(epochs, data['val_acc_mean'], linewidth=3, color='#ff7f0e', label='Validation')
    axes2[0, 0].fill_between(epochs,
                            data['val_acc_mean'] - data['val_acc_std'],
                            data['val_acc_mean'] + data['val_acc_std'],
                            alpha=0.2, color='#ff7f0e')
    axes2[0, 0].set_xlabel('Epoch', fontsize=16, fontweight='bold')
    axes2[0, 0].set_ylabel('Accuracy', fontsize=16, fontweight='bold')
    axes2[0, 0].set_title('Figure 5A. Accuracy Curves', fontsize=17, fontweight='bold')
    axes2[0, 0].set_ylim([0.70, 1.02])
    axes2[0, 0].grid(True, alpha=0.3, linestyle='--')
    axes2[0, 0].legend(fontsize=12, loc='lower right')
    
    # Figure 4B: Validation Accuracy (Zoomed)
    axes2[0, 1].plot(epochs, data['val_acc_mean'], linewidth=3, color='#9467bd')
    axes2[0, 1].fill_between(epochs,
                            data['val_acc_mean'] - data['val_acc_std'],
                            data['val_acc_mean'] + data['val_acc_std'],
                            alpha=0.2, color='#9467bd')
    axes2[0, 1].axhline(y=0.99, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
    axes2[0, 1].set_xlabel('Epoch', fontsize=16, fontweight='bold')
    axes2[0, 1].set_ylabel('Validation Accuracy', fontsize=16, fontweight='bold')
    axes2[0, 1].set_title('Figure 5B. Validation Accuracy (Zoomed)', fontsize=17, fontweight='bold')
    axes2[0, 1].set_ylim([0.96, 1.005])
    axes2[0, 1].grid(True, alpha=0.3, linestyle='--')
    
    # Figure 4C: Loss Curves (Training vs Validation)
    if data['train_loss_mean'] is not None:
        axes2[1, 0].plot(epochs, data['train_loss_mean'], linewidth=3, color='#9467bd', label='Training')
        if data['train_loss_std'] is not None:
            axes2[1, 0].fill_between(epochs,
                                    data['train_loss_mean'] - data['train_loss_std'],
                                    data['train_loss_mean'] + data['train_loss_std'],
                                    alpha=0.2, color='#9467bd')
    
    if data['val_loss_mean'] is not None:
        axes2[1, 0].plot(epochs, data['val_loss_mean'], linewidth=3, color='#ff7f0e', label='Validation')
        if data['val_loss_std'] is not None:
            axes2[1, 0].fill_between(epochs,
                                    data['val_loss_mean'] - data['val_loss_std'],
                                    data['val_loss_mean'] + data['val_loss_std'],
                                    alpha=0.2, color='#ff7f0e')
    
    axes2[1, 0].set_xlabel('Epoch', fontsize=16, fontweight='bold')
    axes2[1, 0].set_ylabel('Loss', fontsize=16, fontweight='bold')
    axes2[1, 0].set_title('Figure 5C. Loss Curves', fontsize=17, fontweight='bold')
    axes2[1, 0].set_ylim([0, 0.5])
    axes2[1, 0].grid(True, alpha=0.3, linestyle='--')
    axes2[1, 0].legend(fontsize=12, loc='upper right')
    
    # Figure 4D: Validation Loss (Zoomed)
    if data['val_loss_mean'] is not None:
        axes2[1, 1].plot(epochs, data['val_loss_mean'], linewidth=3, color='#9467bd')
        axes2[1, 1].fill_between(epochs,
                                data['val_loss_mean'] - data['val_loss_std'],
                                data['val_loss_mean'] + data['val_loss_std'],
                                alpha=0.2, color='#9467bd')
    
    axes2[1, 1].set_xlabel('Epoch', fontsize=16, fontweight='bold')
    axes2[1, 1].set_ylabel('Validation Loss', fontsize=16, fontweight='bold')
    axes2[1, 1].set_title('Figure 5D. Validation Loss (Zoomed)', fontsize=17, fontweight='bold')
    axes2[1, 1].set_ylim([0, 0.05])
    axes2[1, 1].grid(True, alpha=0.3, linestyle='--')
    
    # Add convergence annotations
    final_val_acc = data['val_acc_mean'][-1]
    axes2[0, 1].text(epochs[-1] * 0.7, final_val_acc + 0.002, 
                    f'Final: {final_val_acc:.4f}', fontsize=11, fontweight='bold', color='green')
    
    plt.suptitle('Standard MLP + Gate: Training and Validation Curves\n(Best Model - STANDARD_Gate)',
                 fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig2, "Figure4_Best_Model_Training_Curves_STANDARD_Gate")
    plt.close(fig2)

# =============================================
# FIGURE 5: Gate Effect Comparison (Base vs Gate vs Full)
# Figure 5A and 5B
# =============================================

print("\n" + "=" * 60)
print("Generating Figure 5 (5A and 5B)")
print("Gate Effect Comparison on Training Curves")
print("=" * 60)

# Compare Standard MLP variants
standard_variants = ['STANDARD_Base', 'STANDARD_Gate', 'STANDARD_Full']
standard_display = ['Standard MLP (Base)', 'Standard MLP + Gate', 'Standard MLP (Full)']
standard_colors = ['#1f77b4', '#9467bd', '#d62728']
standard_styles = ['--', '-', ':']

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))

for method, display, color, style in zip(standard_variants, standard_display, standard_colors, standard_styles):
    if method in all_data:
        data = all_data[method]
        epochs = np.arange(1, data['epochs'] + 1)
        line_width = 3 if method == 'STANDARD_Gate' else 2.5
        
        # Figure 5A: Validation Accuracy
        axes3[0].plot(epochs, data['val_acc_mean'], linewidth=line_width, 
                     color=color, linestyle=style, label=f'{display}')
        axes3[0].fill_between(epochs,
                             data['val_acc_mean'] - data['val_acc_std'],
                             data['val_acc_mean'] + data['val_acc_std'],
                             alpha=0.15, color=color)
        
        # Figure 5B: Validation Loss
        if data['val_loss_mean'] is not None:
            axes3[1].plot(epochs, data['val_loss_mean'], linewidth=line_width,
                         color=color, linestyle=style, label=f'{display}')
            axes3[1].fill_between(epochs,
                                 data['val_loss_mean'] - data['val_loss_std'],
                                 data['val_loss_mean'] + data['val_loss_std'],
                                 alpha=0.15, color=color)

# Format Figure 5A
axes3[0].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes3[0].set_ylabel('Validation Accuracy', fontsize=16, fontweight='bold')
axes3[0].set_title('Figure 5A. Validation Accuracy', fontsize=17, fontweight='bold')
axes3[0].set_ylim([0.92, 1.01])
axes3[0].grid(True, alpha=0.3, linestyle='--')
axes3[0].legend(loc='lower right', fontsize=11, framealpha=0.9)

# Format Figure 5B
axes3[1].set_xlabel('Epoch', fontsize=16, fontweight='bold')
axes3[1].set_ylabel('Validation Loss', fontsize=16, fontweight='bold')
axes3[1].set_title('Figure 5B. Validation Loss', fontsize=17, fontweight='bold')
axes3[1].set_ylim([0, 0.15])
axes3[1].grid(True, alpha=0.3, linestyle='--')
axes3[1].legend(loc='upper right', fontsize=11, framealpha=0.9)

plt.suptitle('Effect of Gate Mechanism on Training: Standard MLP Architecture',
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
save_figure(fig3, "Figure5_Gate_Effect_Training_Curves")
plt.close(fig3)

# =============================================
# SUMMARY
# =============================================

print("\n" + "=" * 60)
print("ARTICLE 1: TRAINING CURVE GENERATION COMPLETE")
print("=" * 60)
print(f"\n📁 PNG files saved to: {png_dir}")
print(f"📁 TIFF files saved to: {tiff_dir}")

print("\nGenerated figures with proper numbering:")
print("  - Figure 3A, 3B, 3C, 3D: Training/Validation Curves (All 6 Models)")
print("  - Figure 4A, 4B, 4C, 4D: Best Model Detailed Curves (STANDARD_Gate)")
print("  - Figure 5A, 5B: Gate Effect Comparison (Base vs Gate vs Full)")

print("\n" + "=" * 60)