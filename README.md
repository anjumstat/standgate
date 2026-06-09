# STANDARD-Gate: Feature Importance Gate Network for Enzyme Classification

## Overview
This repository contains the complete code for **STANDARD-Gate**, a deep learning framework with a Feature Importance Gate mechanism for interpretable cross-species enzyme classification.

## Scripts (Run in Order)

| # | Script | Purpose |
|---|--------|---------|
| 1 | `01_data_preprocessing.py` | Extract embeddings and labels from UniProt data |
| 2 | `02_standgate_training.py` | Train STANDARD-Gate and baseline models |
| 3 | `03_consolidate_results.py` | Consolidate fold-level CV results |
| 4 | `04_statistical_analysis.py` | Overall statistical analysis |
| 5 | `05_per_config_friedman.py` | Per-configuration Friedman tests |
| 6 | `06_roc_curves.py` | Generate ROC curves |
| 7 | `07_paper_figures.py` | Generate bar charts and boxplots |
| 8 | `08_training_curves.py` | Generate training/validation curves |

## Key Results
- **Best Model**: STANDARD_Gate (Standard MLP + Feature Importance Gate)
- **CV MCC**: 0.960 ± 0.012
- **Test MCC (Rat)**: 0.988
- **AUC**: 0.999

## Dependencies
- Python 3.12
- TensorFlow 2.x
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- SciPy
### 01_data_preprocessing.py

**Purpose**: Unified UniProt data processor for extracting protein embeddings and annotations from Human, Mouse, and Rat species.

**Functionality**:
- Reads HDF5 embedding files and TSV annotation files from three species folders
- Assigns binary labels based on EC number presence (Enzyme = 1, Non-enzyme = 0)
- Filters out proteins with missing annotations
- Creates train/test split (Human+Mouse for training, Rat for external testing)
- Outputs binary CSV files ready for machine learning

**Input**: `D:/Homo/datah/` (Homo_Sapiens/, Mouse/, rat/ folders)
**Output**: `D:/Homo/processed_results_species_split/` (CSV files with embeddings and labels)
### 02_standgate_training.py

**Purpose**: Main training script for STANDARD-Gate (Feature Importance Gate Network) and baseline models.

**Functionality**:
- Implements 6 model variants: Standard MLP (Base, Gate, Full) and ResMLP (Base, Gate, Full)
- Features custom layers: FeatureImportanceGate, RealVariationalDropout, AdaptiveVariationalDropout, DynamicSparsityRegularizer
- Performs stratified 10-fold cross-validation on Human+Mouse data
- Evaluates models on held-out Rat test set
- Grid search over 3 learning rates (0.01, 0.001, 0.0001) and 3 batch sizes (32, 64, 128)

> **Note**: This script is run **9 times** (one per hyperparameter configuration). First for LR=0.01, BS=32; then LR=0.01, BS=64; and so on. Each run produces a separate results folder.

- Total: 54 configurations × 10 folds = 540 training runs
- Saves training histories, predictions, and evaluation metrics

**Key Components**:
- `FeatureImportanceGate`: Learnable gate mechanism for interpretability
- `RealVariationalDropout`: Variational dropout with learnable rates
- `AdaptiveVariationalDropout`: Adaptive version with learnable noise
- `DynamicSparsityRegularizer`: Progressive sparsity enforcement

**Output**: `D:/Homo/Results/Article1_SkipConnection_ExternalSpecies_Results_*/` (9 folders)

**Note**: Results from all 9 runs are combined using `03_consolidate_results.py`.
### 03_consolidate_results.py

**Purpose**: Consolidates fold-level CV results from all 9 hyperparameter configurations into single DataFrames.

**Functionality**:
- Reads `Fold_Metrics.csv` files from all model directories (540 rows total)
- Aggregates results by model, learning rate, and batch size
- Creates summary statistics (mean ± std per configuration)
- Combines test results from all configurations
- Generates visualizations: boxplots and bar charts

**Output**:
- `All_Fold_Level_Results.csv` (540 rows of raw fold data)
- `Fold_Level_Summary_Statistics.csv` (54 configurations)
- `Model_Performance_Summary.csv` (6 models aggregated)
- `All_Test_Results_Combined.csv` (54 test results)
- `Figure_CV_Boxplots_Fold_Level.png`
- `Figure_Mean_MCC_Bar_Chart.png`
### 04_statistical_analysis.py

**Purpose**: Performs comprehensive statistical analysis on fold-level CV results.

**Functionality**:
- Friedman test for comparing all 6 models (repeated measures)
- Mann-Whitney U test for Standard MLP vs ResMLP comparison
- One-way ANOVA for Base vs Gate vs Full component comparison
- Post-hoc pairwise t-tests with Bonferroni correction
- Learning rate and batch size effect analysis (ANOVA)
- CV vs Test correlation (Pearson correlation)
- Cohen's d effect size calculation

**Statistical Tests Used**:
- Friedman (non-parametric, repeated measures)
- Mann-Whitney U
- One-way ANOVA
- Independent t-tests (with Bonferroni correction)
- Pearson correlation

**Output**: `Statistical_Summary_Fold_Level.csv`
### 05_per_config_friedman.py

**Purpose**: Performs Friedman test for each hyperparameter configuration separately to assess consistency.

**Functionality**:
- For each of the 9 (learning rate, batch size) combinations
- Runs Friedman test comparing all 6 models (10 folds each)
- Performs pairwise Wilcoxon signed-rank tests with Bonferroni correction
- Identifies best model per configuration
- Counts how often each model is best across configurations

**Key Findings**:
- Gate and Base models statistically equivalent in 17/18 comparisons
- Full models significantly worse in all configurations

**Output**: `Per_Configuration_Friedman_Results.csv`
### 06_roc_curves.py

**Purpose**: Generates publication-ready ROC curves for all models on the Rat test set.

**Functionality**:
- Loads test predictions from all_models_independent_test directories
- Computes ROC curves and AUC scores for all 6 models
- Creates three figures:
  - Figure 2A/2B: All 6 models (Full + Zoomed views)
  - Figure 3A/3B: Best models only (STANDARD_Gate vs baselines)
  - Figure 4A/4B: Gate mechanism effect (Standard MLP vs ResMLP separately)
- Features zoomed view for high-performance region (FPR ≤ 0.15, TPR ≥ 0.92)
- Publication-ready formatting (300 DPI, bold fonts, TIFF/PNG/PDF)

**Output**: `D:/Homo/Results/Article1_ROC_Curves_Zoomed1/` (PNG, TIFF, PDF files)
### 07_paper_figures.py

**Purpose**: Generates additional publication-ready figures for the manuscript.

**Functionality**:
- Figure 1A/1B: Hyperparameter effects (Heatmap + Bar chart)
- Figure 3: Model ranking (Bar chart with MCC, F1, AUC)
- Figure 4: Cross-validation boxplots (MCC distribution with gold borders for Gate models)

**Figure Details**:
- Figure 1A: Heatmap of mean MCC across learning rates and batch sizes
- Figure 1B: Bar chart of mean MCC by learning rate
- Figure 3: Performance ranking of all 6 models
- Figure 4: Boxplots showing MCC distribution across 10 folds

**Output**: `D:/Homo/Results/Article1_Paper_Figures/` (PNG, TIFF files)
### 08_training_curves.py

**Purpose**: Generates training and validation curves from saved .npy history files.

**Functionality**:
- Loads training histories from all 10 CV folds for each model
- Computes mean ± standard deviation across folds
- Creates three figures:
  - Figure 5A-5D: All 6 models (Training/Validation Accuracy & Loss)
  - Figure 5A-5D (second): Best model (STANDARD_Gate) detailed curves
  - Figure 5A-5B: Gate effect comparison (Base vs Gate vs Full)

**Key Features**:
- Shaded confidence bands (±1 std deviation)
- Zoomed views for high-performance regions
- Convergence annotations for best model

**Output**: `D:/Homo/Results/Article1_Training_Curves1/` (PNG, TIFF files)
