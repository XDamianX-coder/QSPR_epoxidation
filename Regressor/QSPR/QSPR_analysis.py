"""
ADVANCED QSPR ANALYSIS - MAIN EXECUTION SCRIPT
==============================================

Complete 7-step QSPR pipeline that imports functions and classes from:
  module/models_creation.py

This script:
✓ Loads data and calculates descriptors
✓ Performs advanced feature selection
✓ Runs baseline comparison (dummy + target shuffling)
✓ Optimizes hyperparameters (GridSearchCV)
✓ Trains multiple ML algorithms
✓ Compiles comprehensive results
✓ Quantifies uncertainty & AOA analysis
✓ Exports results to Excel

Location: QSPR/QSPR_analysis.py
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional

import os
os.environ['SKLEARN_PARALLEL_WARNING'] = '0'

import warnings
warnings.filterwarnings("ignore")

class QSPRConfig:
    """Automatic search for config.yaml."""
    def __init__(self, config_name: str = "config.yaml"):
        self.config_path = self._find_config(config_name)
        self.config = self._load()
        #print(f"✅ Config loaded: {self.config_path.absolute()}")
    
    def _find_config(self, config_name: str) -> Path:
        here = Path(__file__).parent / config_name
        if here.exists(): return here
        qspr_dir = Path(__file__).parent.parent / "QSPR" / config_name  
        if qspr_dir.exists(): return qspr_dir
        cwd = Path.cwd() / config_name
        if cwd.exists(): return cwd
        raise FileNotFoundError(f"❌ config.yaml not found near {__file__}")

    def _load(self) -> Dict[str, Any]:
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def get(self, key_path: str, default: Any = None) -> Any:
        if '.' not in key_path:
            return self.config.get(key_path, default)
        
        keys = key_path.split('.')
        value = self.config
        
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        
        return value or default

CONFIG = QSPRConfig()


import sys
from pathlib import Path
from datetime import datetime

# Add module folder to path
module_path = Path(__file__).parent.parent / 'module'
sys.path.insert(0, str(module_path))

# Import from models_creation module
from models_creation import (
    prepare_data_from_csvs,
    select_features_advanced,
    prepare_model,
    print_feature_correlations,
    BaselineModels,
    HyperparameterOptimizer,
    RigorousValidator,
    AdvancedFeatureSelector,
    CircuSDescriptorCalculator,
)

from hyperparameters import HyperparametersDisplay

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold


# =============================================================================
# DUAL WRITER: SAVES CONSOLE OUTPUT TO FILE
# =============================================================================

class DualWriter:
    """Dual output writer: console + log file simultaneously.
    
    Args:
        filename (str): Log file path for persistent output.
    
    Methods:
        write(msg): Write to both terminal and file
        flush(): Immediate flush for real-time logging
        close(): Close log file
    """
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


# =============================================================================
# FEATURE PRE-FILTERING UTILITIES
# =============================================================================

def drop_high_nan_features(X, target_col='ee', max_nan_ratio=0.2):
    """Remove features with excessive missing values (> max_nan_ratio).
    
    Args:
        X (pd.DataFrame): Input features + optional target column.
        targetcol (str, optional): Target column name to preserve.
        maxnanratio (float): Maximum NaN ratio (0.0-1.0) to retain.
    
    Returns:
        tuple: (filtered_df, kept_columns) - Cleaned data + column names.
    
    Notes:
        Protects target column from removal. Handles edge cases gracefully.
    """
    max_nan_ratio = max_nan_ratio or CONFIG.get('filters.nan_threshold', 0.2)

    if target_col is not None and target_col in X.columns:
        features = X.drop(columns=[target_col])
        target = X[[target_col]]
    else:
        features = X
        target = None
    
    nan_ratio = features.isna().mean()
    kept_cols = nan_ratio[nan_ratio <= max_nan_ratio].index.tolist()
    
    print(f"\n[NaN Filter]")
    print(f"  Start features: {features.shape[1]}")
    print(f"  Kept features:  {len(kept_cols)}")
    print(f"  Removed:        {features.shape[1] - len(kept_cols)}")
    
    X_reduced = features[kept_cols]
    if target is not None:
        X_reduced = pd.concat([X_reduced, target], axis=1)
    
    return X_reduced, kept_cols


def remove_low_variance_features(X, target_col='ee', threshold=0.01):
    """Remove near-constant features using VarianceThreshold.
    
    Args:
        X (pd.DataFrame): Input features + optional target column.
        targetcol (str, optional): Target column name to preserve.
        threshold (float): Minimum variance to retain features.
    
    Returns:
        tuple: (filtered_df, kept_columns) - Variance-filtered data.
    
    Notes:
        Uses sklearn VarianceThreshold on numeric columns only.
        Target column protected from removal.
    """   
    threshold = threshold or CONFIG.get('filters.variance_threshold', 0.01)

    if target_col is not None and target_col in X.columns:
        features = X.drop(columns=[target_col])
        target = X[[target_col]]
    else:
        features = X
        target = None
    
    numeric_cols = features.select_dtypes(include=['number']).columns
    X_numeric = features[numeric_cols]
    
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X_numeric)
    
    kept_cols = [col for col, keep in zip(numeric_cols, selector.get_support()) if keep]
    
    X_filtered = selector.transform(X_numeric)
    
    print(f"\n[Variance Filter]")
    print(f" Start features: {len(numeric_cols)}")
    print(f" Kept features: {len(kept_cols)}")
    print(f" Removed: {len(numeric_cols) - len(kept_cols)}")
    
    X_reduced = pd.DataFrame(X_filtered, columns=kept_cols, index=X_numeric.index)
    
    if target is not None:
        X_reduced = pd.concat([X_reduced, target], axis=1)
    
    return X_reduced, kept_cols


def drop_highly_correlated_features(train_data, target_col='ee', threshold=0.95):
    """Remove highly collinear feature pairs (|corr| > threshold).
    
    Args:
        traindata (pd.DataFrame): Training data (TRAINING ONLY).
        targetcol (str, optional): Target column to preserve.
        threshold (float): Maximum absolute correlation (0.0-1.0).
    
    Returns:
        tuple: (reduced_df, kept_columns) - Collinearity-filtered data.
    
    Notes:
        - Upper triangle correlation matrix (avoids double-counting)
        - Fills NaNs with 0 before correlation
        - Edge case: <2 features → returns original
    """    
    threshold = threshold or CONFIG.get('filters.correlation_threshold', 0.95)

    features = train_data.drop(columns=[target_col]).select_dtypes(include=['number'])
    target = train_data[[target_col]]
    
    # EDGE CASE #1: Less than 2 features
    if features.shape[1] < 2:
        print(f"⚠️  Only {features.shape[1]} feature(s), skipping")
        return pd.concat([features, target], axis=1), features.columns.tolist()
    
    # EDGE CASE #2: NaN in features
    if features.isna().any().any():
        features = features.fillna(0)
    
    corr = features.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept = [c for c in features.columns if c not in to_drop]
    
    print(f"\n[Collinearity Filter]")
    print(f"  Start features: {features.shape[1]}")
    print(f"  Kept features:  {len(kept)}")
    print(f"  Removed:        {len(to_drop)}")
    
    reduced = pd.concat([features[kept], target], axis=1)
    return reduced, kept
# =============================================================================
# COMPLETE ANALYSIS WORKFLOW CLASS
# =============================================================================

class AdvancedQSPRAnalysis:
    """Complete 7-step QSPR pipeline with chemical descriptors and ML.
    
    **Pipeline Steps**:
    1. Load data + compute descriptors (Mordred/Morgan/Sterimol/CircuS)
    2. Feature selection (consensus voting: perm/RFE/MI on TRAIN only)  
    3. Baseline comparisons (dummy + target shuffling)
    4. Hyperparameter optimization (GridSearchCV ×7 models)
    5. Train models + CV/bootstrap/AOA validation
    6. Compile results table (Excel export)
    7. Uncertainty quantification + statistical significance
    
    Args:
        traincsv (str): Training data path (SMILES + target)
        testcsv (str): Test data path (SMILES only)
        targetcol (str): Target property column name
        descriptordir (str): Output directory for descriptors
        includecircus (bool): Add DOPtools CircuS fragments
        includechyline (bool): Add DOPtools ChyLine fragments
    """
    
    def __init__(self, 
                train_csv: Optional[str] = None,
                test_csv: Optional[str] = None,
                target_col: Optional[str] = None,
                descriptor_dir: Optional[str] = None,
                include_circus: Optional[bool] = None,
                include_chyline: Optional[bool] = None):
        """Config-driven initialization."""

        # Config defaults
        self.train_csv = train_csv or CONFIG.get('data.train_file')
        self.test_csv = test_csv or CONFIG.get('data.test_file')
        self.target_col = target_col or CONFIG.get('data.target_col')
        self.descriptor_dir = descriptor_dir or CONFIG.get('paths.descriptors')
        
        desc_config = CONFIG.get('descriptors')

        circus_config = desc_config.get('circus', {})
        self.include_circus = circus_config.get('enabled', False)
        
        chyline_config = desc_config.get('chyline', {})
        self.include_chyline = chyline_config.get('enabled', False)
        
        self.results = {}

    
    def step1_load_and_prepare_data(self):
        """Step 1: Load CSVs + compute comprehensive chemical descriptors.
    
        Computes 5 descriptor families on combined train/test data:
        - Mordred: 1600+ 2D/3D physicochemical properties
        - Morgan FP: 2048-bit radius=2 fingerprints (counts)
        - Sterimol: L/B1/B5 steric parameters per atom
        - Electronic: Electronegativity/polarizability per atom  
        - ChemBERTa: 384-dim learned embeddings (optional)
        - CircuS/ChyLine: Fragment counts (optional)
        
        Returns:
            self: Updated instance with self.traindata, self.testdata
        """
        print("\n" + "█"*75)
        print("█" + " STEP 1: DATA LOADING & DESCRIPTOR CALCULATION ".center(73) + "█")
        print("█"*75)
        
        print(f"\nLoading data from: {self.train_csv}")
        print(f"Including CircuS descriptors: {self.include_circus}")
        print(f"Including ChyLine descriptors: {self.include_chyline}")
        
        self.train_data, self.test_data = prepare_data_from_csvs(
            train_csv=self.train_csv,
            test_csv=self.test_csv,
            target_col=self.target_col,
            output_dir=self.descriptor_dir
)
        # Assuming self.train_data and self.test_data are your DataFrames
        self.data = pd.concat([self.train_data, self.test_data], ignore_index=True) #keep original order
        print(f"\n✓ Data loaded: {self.data.shape[0]} samples × {self.data.shape[1]} features")
        print(f"  Descriptor breakdown:")
        print(f"    - Mordred: 1600+")
        print(f"    - Morgan FP: 2048 bits")
        print(f"    - Sterimol: L, B1, B5 parameters")
        print(f"    - Electronic: Electronegativity, Polarizability")
        print(f"    - ChemBERTa: 384-dim transfer learning")
        if self.include_circus:
            print(f"    - CircuS: Fragment-based descriptors")
        if self.include_chyline:
            print(f"    - ChyLine: Alternative fragment descriptors")
        print(f"\n✓ Target range: [{self.data[self.target_col].min():.1f}, {self.data[self.target_col].max():.1f}]")
        print(f"✓ Target std: {self.data[self.target_col].std():.2f}")
        print(f"✓ Target mean: {self.data[self.target_col].mean():.2f}")
        
        return self

    
    def step2_feature_selection(self, method='consensus', n_features=20):
        """Step 2: 3-stage feature selection (TRAINING DATA ONLY).
    
        **Stage 1 - Pre-filtering** (Aggressive, unscaled):
        - Drop >20% NaN columns
        - Remove <1% variance features  
        - Eliminate |corr|>0.95 collinear pairs
        
        **Stage 2 - Advanced selection** (model-aware):
        | Method | Description |
        |--------|-------------|
        | consensus | ≥2 methods agree (perm/RFE/MI) |
        | permutation | GB permutation importance (20 repeats) |
        | rfe | Recursive Feature Elimination (RF) |
        | mutualinfo | Information-theoretic ranking |
        
        **Stage 3**: Print feature-target correlations (Pearson)
        
        Args:
            method (str): Selection method ('consensus', 'rfe', etc.)
            nfeatures (int): Target number of final features
        
        Returns:
            self: Updated with self.selectedfeatures, self.correlationdf
        """
        print("\n" + "█"*75)
        print("█" + " STEP 2: ADVANCED FEATURE SELECTION (CONSENSUS VOTING) ".center(73) + "█")
        print("█"*75)
        
        print("\nSelecting features using multiple methods:")
        print("├─ Permutation importance (model-aware)")
        print("├─ Recursive Feature Elimination (RFE)")
        print("├─ Mutual information (information-theoretic)")
        print("└─ CONSENSUS (≥2 methods must agree)")
        
        X = self.data.drop(self.target_col, axis=1)
        
        train_data_filtered = self.train_data.copy()

        train_data = train_data_filtered
        train_data[self.target_col] = self.train_data[self.target_col]
        

        # ===== PRE-FILTERING PIPELINE (on training data only) =====
    
        print("\n" + "="*75)
        print("PRE-FILTERING PIPELINE (Training Data Only)")
        print("="*75)
        
        print(f"\nStarting with: {train_data.shape[0]} samples × {train_data.shape[1]-1} features")
        
        # Step 1: Drop high-NaN features
        train_data, cols1 = drop_high_nan_features(
            train_data,
            target_col=self.target_col,  # ← PROTECTS 'ee'
            max_nan_ratio=0.2)
        
        # Step 2: Remove low-variance features
        train_data, cols2 = remove_low_variance_features(
            train_data,
            target_col=self.target_col,  # ← PROTECTS 'ee'
            threshold=0.01)
        
        # Step 3: Drop highly correlated features
        train_data, cols3 = drop_highly_correlated_features(
            train_data,
            target_col=self.target_col,  # ← PROTECTS 'ee'
            threshold=0.95)

        
        print(f"\n[Summary] After all filters: {train_data.shape[0]} samples × {train_data.shape[1]-1} features")
        print(f"[Summary] Reduction: {X.shape[1]} → {train_data.shape[1]-1} ({100*(1 - (train_data.shape[1]-1)/X.shape[1]):.1f}%)")
        
        # ===== ADVANCED FEATURE SELECTION ON FILTERED DATA =====


        self.selected_features = select_features_advanced(train_data,             # <- ONLY TRAINING
                                                          self.target_col, method=method, n_features=n_features)
        
        

        print(f"\n✓ Selected features: {len(self.selected_features)}")
        print(f"  Removed: {self.data.shape[1] - len(self.selected_features) - 1}")
        print(f"  Ratio: {100 * len(self.selected_features) / (self.data.shape[1]-1):.1f}%")
        print(f"\n  Selected features list:")
        for idx, feat in enumerate(self.selected_features['feature'], 1):
            print(f"  {idx:2d}. {feat}")
        
        # Feature correlations
        print("\n" + "="*75)
        self.correlation_df = print_feature_correlations(
            train_data,
            self.selected_features, self.target_col
        )
        
        return self
    
    def step3_baseline_comparison(self):
        """Step 3: Statistical baselines using selected features.
    
        **Baselines**:
        1. **Dummy Mean**: Predicts training mean (absolute floor)
        2. **Target Shuffling**: 100x null hypothesis (strongest test)
        
        Saves selected train/test data to CSV:
        ../Results/SelectedData/RS{rs}_{method}_{nfeat}_*.csv
        
        Returns:
            dict: Baseline metrics (dummy_rmse, null_mean/std/distribution)
        """
        print("\n" + "█"*75)
        print("█" + " STEP 3: BASELINE MODEL COMPARISONS ".center(73) + "█")
        print("█"*75)
        
        # Use SELECTED FEATURES ONLY (chosen from training data)
        selected_feature_list = list(self.selected_features['feature'])
        
        # Extract selected features from train/test sets (from Step 2)
        self.X_train_selected = self.train_data[selected_feature_list].fillna(self.train_data.mean())
        self.X_test_selected = self.test_data[selected_feature_list].fillna(self.train_data.mean())

        self.X_train = self.X_train_selected
        self.X_test = self.X_test_selected

        self.y_train = self.train_data[self.target_col]
        self.y_test = self.test_data[self.target_col]

        # Define output directory and create it if it doesn't exist
        out_dir = Path(CONFIG.get('paths.results')) / "Selected_Data"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Create a unique tag for the filename
        # NOTE: You must set self.current_method and self.current_nfeatures in your main loop
        tag = f"RS{self.random_state}_{self.current_method}_n{self.current_nfeatures}"


        # Prepare DataFrames with features and target
        train_df_to_save = self.train_data[selected_feature_list].copy()
        train_df_to_save['ee'] = self.y_train
        test_df_to_save = self.test_data[selected_feature_list].copy()
        test_df_to_save['ee'] = self.y_test

        # Define file paths
        train_path = out_dir / f"{tag}_train_data.csv"
        test_path = out_dir / f"{tag}_test_data.csv"

        # Save to CSV
        train_df_to_save.to_csv(train_path, index=True)
        test_df_to_save.to_csv(test_path, index=True)

        print(f"\n[Data Saved] Training data -> {train_path}")
        print(f"[Data Saved] Test data     -> {test_path}")
        # =============================================================
        
        print(f"\nUsing SELECTED FEATURES only:")
        print(f"├─ Training set shape: {self.train_data.shape}")
        print(f"├─ Test set shape: {self.test_data.shape}")
        print(f"└─ Number of features: {self.train_data.shape}")
        print(f"\nNote: Features were selected from training data ONLY (Step 2)")
        print(f"      Test data was NOT used for feature selection\n")
        
        baselines = {}
        
        # Baseline 1: Dummy Mean
        print("1. Dummy Mean Predictor")
        dummy_rmse, dummy_r2 = BaselineModels.baseline_dummy_mean(
            self.y_train, self.y_test)
        baselines['dummy'] = {'RMSE': dummy_rmse, 'R2': dummy_r2}
        print(f"   RMSE: {dummy_rmse:.2f}")
        print(f"   R²: {dummy_r2:.4f}")
        print(f"   (Predicts mean of training target for all samples)")
        
        # Baseline 2: Target Shuffling
        print("\n2. Target Shuffling Test (100 permutations)")
        null_mean, null_std, null_list = BaselineModels.baseline_target_shuffling(
            self.X_train_selected, self.X_test_selected, self.y_train, self.y_test, n_shuffles=100)
        baselines['target_shuffling'] = {
            'null_mean': null_mean,
            'null_std': null_std,
            'null_distribution': null_list
        }
        print(f"   Null RMSE: {null_mean:.2f} ± {null_std:.2f}")
        print(f"   Interpretation: Randomly shuffled target gives RMSE = {null_mean:.2f}")
        print(f"   Your models should achieve RMSE << {null_mean:.2f} to be significant")
        
        # Store results for later steps
        self.baselines = baselines

        self.null_distribution = null_list

        
        return baselines

    
    def step4_hyperparameter_optimization(self, algorithms=['RandomForestRegressor', 'XGBoost', 'GradientBoosting', 'Ridge', 'DecisionTree', 'KNN', 'SVR']):
        """Step 4: GridSearchCV hyperparameter optimization (7 models).
    
        **Models**:
        | Algorithm |
        |-----------|
        | RandomForest |
        | XGBoost |
        | GradientBoosting |
        | Ridge |
        | DecisionTree |
        | KNN |
        | SVR |
        
        Args:
            algorithms (list): ML models to optimize
        
        Returns:
            dict: {model_name: (best_params, best_score, n_combinations)}
        """ 
        print("\n" + "█"*75)
        print("█" + " STEP 4: HYPERPARAMETER OPTIMIZATION (GRIDSEARCHCV) ".center(73) + "█")
        print("█"*75)
        
        opt_results = {}
        
        if 'RandomForestRegressor' in algorithms:
            print("\n1️⃣  Optimizing Random Forest hyperparameters...")
            HyperparametersDisplay.print_hyperparameters('RANDOM_FOREST')
            rf_opt = HyperparameterOptimizer.optimize_random_forest(
                self.X_train, self.y_train, cv=5)
            opt_results['RandomForestRegressor'] = rf_opt
            
            print(f"   ✓ Best n_estimators: {rf_opt['best_params']['model__n_estimators']}")
            print(f"   ✓ Best max_depth: {rf_opt['best_params']['model__max_depth']}")
            print(f"   ✓ Best max_features: {rf_opt['best_params']['model__max_features']}")
            print(f"   ✓ Best bootstrap: {rf_opt['best_params']['model__bootstrap']}")
            print(f"   ✓ Best min_samples_split: {rf_opt['best_params']['model__min_samples_split']}")
            print(f"   ✓ Best min_samples_leaf: {rf_opt['best_params']['model__min_samples_leaf']}")
            print(f"   ✓ CV RMSE: {-rf_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {rf_opt['n_combinations']}")

        if 'XGBoost' in algorithms:
            print("\n2️⃣  Optimizing XGBoost hyperparameters...")
            HyperparametersDisplay.print_hyperparameters('XGBOOST')
            xgb_opt = HyperparameterOptimizer.optimize_xgboost(
                self.X_train, self.y_train, cv=5)
            opt_results['XGBoost'] = xgb_opt
            
            print(f"   ✓ Best n_estimators: {xgb_opt['best_params']['model__n_estimators']}")
            print(f"   ✓ Best learning_rate: {xgb_opt['best_params']['model__learning_rate']}")
            print(f"   ✓ Best colsample_bytree: {xgb_opt['best_params']['model__colsample_bytree']}")
            print(f"   ✓ Best max_depth: {xgb_opt['best_params']['model__max_depth']}")
            print(f"   ✓ Best subsample: {xgb_opt['best_params']['model__subsample']}")
            print(f"   ✓ Best reg_alpha: {xgb_opt['best_params']['model__reg_alpha']}")
            print(f"   ✓ Best reg_lambda: {xgb_opt['best_params']['model__reg_lambda']}")
            print(f"   ✓ Best min_child_weight: {xgb_opt['best_params']['model__min_child_weight']}")
            print(f"   ✓ CV RMSE: {-xgb_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {xgb_opt['n_combinations']}")

        if 'GradientBoosting' in algorithms:
            print("\n3️⃣  Optimizing Gradient Boosting hyperparameters...")
            HyperparametersDisplay.print_hyperparameters('GRADIENT_BOOSTING')
            gb_opt = HyperparameterOptimizer.optimize_gradient_boosting(
                self.X_train, self.y_train, cv=5)
            opt_results['GradientBoosting'] = gb_opt
            
            print(f"   ✓ Best n_estimators: {gb_opt['best_params']['model__n_estimators']}")
            print(f"   ✓ Best learning_rate: {gb_opt['best_params']['model__learning_rate']}")
            print(f"   ✓ Best max_depth: {gb_opt['best_params']['model__max_depth']}")
            print(f"   ✓ Best subsample: {gb_opt['best_params']['model__subsample']}")
            print(f"   ✓ Best max_features: {gb_opt['best_params']['model__max_features']}")
            print(f"   ✓ Best min_samples_split: {gb_opt['best_params']['model__min_samples_split']}")
            print(f"   ✓ Best min_samples_leaf: {gb_opt['best_params']['model__min_samples_leaf']}")
            print(f"   ✓ CV RMSE: {-gb_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {gb_opt['n_combinations']}")

        if 'Ridge' in algorithms:
            print("\n4️⃣  Optimizing Ridge Regression (Multiple Linear Regression)...")
            HyperparametersDisplay.print_hyperparameters('RIDGE_REGRESSION')
            ridge_opt = HyperparameterOptimizer.optimize_ridge_regression(
                self.X_train, self.y_train, cv=5)
            opt_results['Ridge'] = ridge_opt
            
            print(f"   ✓ Best alpha: {ridge_opt['best_params']['model__alpha']}")
            print(f"   ✓ Best solver: {ridge_opt['best_params']['model__solver']}")
            print(f"   ✓ Fit intercept: {ridge_opt['best_params']['model__fit_intercept']}")
            print(f"   ✓ CV RMSE: {-ridge_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {ridge_opt['n_combinations']}")

        if 'DecisionTree' in algorithms:
            print("\n5️⃣  Optimizing Decision Tree Regressor...")
            HyperparametersDisplay.print_hyperparameters('DECISION_TREE')
            dt_opt = HyperparameterOptimizer.optimize_decision_tree(
                self.X_train, self.y_train, cv=5)
            opt_results['DecisionTree'] = dt_opt
            
            print(f"   ✓ Best max_depth: {dt_opt['best_params']['model__max_depth']}")
            print(f"   ✓ Best min_samples_split: {dt_opt['best_params']['model__min_samples_split']}")
            print(f"   ✓ Best criterion: {dt_opt['best_params']['model__criterion']}")
            print(f"   ✓ Best splitter: {dt_opt['best_params']['model__splitter']}")
            print(f"   ✓ Best max_features: {dt_opt['best_params']['model__max_features']}")
            print(f"   ✓ CV RMSE: {-dt_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {dt_opt['n_combinations']}")

        if 'KNN' in algorithms:
            print("\n6️⃣  Optimizing K-Nearest Neighbors Regressor...")
            HyperparametersDisplay.print_hyperparameters('KNN')
            knn_opt = HyperparameterOptimizer.optimize_knn(
                self.X_train, self.y_train, cv=5)
            opt_results['KNN'] = knn_opt
            
            print(f"   ✓ Best n_neighbors: {knn_opt['best_params']['model__n_neighbors']}")
            print(f"   ✓ Best weights: {knn_opt['best_params']['model__weights']}")
            print(f"   ✓ Best algorithm: {knn_opt['best_params']['model__algorithm']}")
            print(f"   ✓ Best metric: {knn_opt['best_params']['model__metric']}")
            print(f"   ✓ CV RMSE: {-knn_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {knn_opt['n_combinations']}")

        if 'SVR' in algorithms:
            print("\n7️⃣  Optimizing Support Vector Regressor...")
            HyperparametersDisplay.print_hyperparameters('SVM')
            svr_opt = HyperparameterOptimizer.optimize_svr(
                self.X_train, self.y_train, cv=5)
            opt_results['SVR'] = svr_opt
            
            print(f"   ✓ Best C: {svr_opt['best_params']['model__C']}")
            print(f"   ✓ Best kernel: {svr_opt['best_params']['model__kernel']}")
            print(f"   ✓ Best gamma: {svr_opt['best_params']['model__gamma']}")
            print(f"   ✓ Best epsilon: {svr_opt['best_params']['model__epsilon']}")
            print(f"   ✓ CV RMSE: {-svr_opt['best_score']:.4f}")
            print(f"   ✓ Combinations tested: {svr_opt['n_combinations']}")

        self.hyperopt_results = opt_results
        return opt_results
    
    def step5_train_models(self, algorithms=['RandomForestRegressor', 'XGBoost', 'GradientBoosting', 'Ridge', 'DecisionTree', 'KNN', 'SVR']):
        """Step 5: Train optimized models + comprehensive validation.
    
        For each model:
        1. Train with best hyperparameters
        2. 5-fold CV (R²±σ, RMSE±σ)
        3. Bootstrap CIs (100x resampling)
        4. AOA analysis (Delaunay triangulation PCA-space)
        5. t-test vs null hypothesis (p-value, significance)
        
        Saves models: ../Results/TrainedModels/RS{rs}_{algo}.pkl
        
        Returns:
            list: Model results dictionary
        """ 
        print("\n" + "█"*75)
        print("█" + " STEP 5: TRAINING ML ALGORITHMS ".center(73) + "█")
        print("█"*75)
        
        model_results = []
        
        for idx, algo in enumerate(algorithms, 1):
            print(f"\n{idx}. Training {algo}...")
            
            # Get optimized hyperparameters
            optimized_pipeline = None
            if algo in self.hyperopt_results:
                optimized_pipeline = self.hyperopt_results[algo]['model']
            
            # Train and validate
            result = prepare_model(
                self.X_train_selected, self.X_test_selected,
                self.y_train, self.y_test,
                cv_folds=5, prefit_model=optimized_pipeline)
            
            # Define output directory for models and create it
            model_out_dir = Path(CONFIG.get('paths.models'))
            model_out_dir.mkdir(parents=True, exist_ok=True)

            # Create a unique tag for the model filename
            # This relies on self.current_method and self.current_nfeatures being set in main loop
            tag = f"RS{self.random_state}_{self.current_method}_n{self.current_nfeatures}_{algo}"
            model_path = model_out_dir / f"{tag}_model.pkl"

            import joblib

            # Save the trained model object from the result dictionary
            joblib.dump(result['model'], model_path)

            # Add the model's path to the results dictionary for tracking
            result['model_path'] = str(model_path)

            print(f"   [Model Saved] -> {model_path}")
            # =============================================================
            
            # Statistical test
            stat_test = RigorousValidator.statistical_test(
                result['test_rmse'], self.null_distribution)
            
            result['algorithm'] = algo
            result['p_value'] = stat_test['p_value']
            result['significant'] = stat_test['significant']
            
            #print(f"   Train R²: {result['train_r2']:.3f}")
            #print(f"   Test R²: {result['test_r2']:.3f}")
            #print(f"   CV R²: {result['cv_r2_mean']:.3f} ± {result['cv_r2_std']:.3f}")

            print(f"   Train RMSE: {result['train_rmse']:.2f}")
            print(f"   Test RMSE: {result['test_rmse']:.2f}")
            print(f"   CV RMSE: {result['cv_rmse_mean']:.2f} ± {result['cv_rmse_std']:.2f}")

            print(f"   (R²: Train={result['train_r2']:.2f}, Test={result['test_r2']:.2f}, CV={result['cv_r2_mean']:.2f} ± {result['cv_r2_std']:.3f})")


            print(f"   Null RMSE: {stat_test['null_rmse_mean']:.2f} ± {stat_test['null_rmse_std']:.2f}")
            print(f"   Test RMSE: {result['test_rmse']:.2f} (threshold: {stat_test['threshold_good']:.2f})")

            if stat_test['truly_significant']:
                print(f"   p-value: {stat_test['p_value']:.2e} ✓ TRULY SIGNIFICANT")
            elif stat_test['significant']:
                print(f"   p-value: {stat_test['p_value']:.2e} ✓ Significant")
            elif stat_test['better_than_null']:
                print(f"   p-value: {stat_test['p_value']:.2e} ⚠️ Better but not sig.")
            else:
                print(f"   p-value: {stat_test['p_value']:.2e} ✗ WORSE THAN RANDOM")
        
            # Store results for compilation
            model_results.append(result)
        
        self.model_results = model_results
        
        return model_results
    
    def step6_compile_results(self):
        """Step 6: Comprehensive results table compilation.
    
        Creates Excel sheet with:
        | Algorithm | TrainR² | TestR² | CVR²±σ | RMSE±σ | p-value | Significant |
        
        Ranks models by TestR², highlights top-3, exports to Excel.
        
        Returns:
            pd.DataFrame: Complete results table
        """
        print("\n" + "█"*75)
        print("█" + " STEP 6: RESULTS COMPILATION & ANALYSIS ".center(73) + "█")
        print("█"*75)
        
        results_data = []
        for result in self.model_results:
            results_data.append({
                'Algorithm': result['algorithm'],
                'Train_R2': result['train_r2'],
                'Test_R2': result['test_r2'],
                'Train_RMSE': result['train_rmse'],
                'Test_RMSE': result['test_rmse'],
                'CV_R2_Mean': result['cv_r2_mean'],
                'CV_R2_Std': result['cv_r2_std'],
                'CV_RMSE_Mean': result['cv_rmse_mean'],
                'CV_RMSE_Std': result['cv_rmse_std'],
                'P_Value': result['p_value'],
                'Significant': result['significant'],
            })
        
        self.results_df = pd.DataFrame(results_data)
        
        # Print summary
        print("\nBEST MODELS (by Test RMSE):")
        print("-" * 70)
        for idx, row in self.results_df.nsmallest(3, 'Test_RMSE').iterrows():
            sig = "✓" if row['Significant'] else "✗"
            print(f"{sig} {row['Algorithm']:20} | RMSE={row['Test_RMSE']:.3f}, R²={row['Test_R2']:.1f}, p={row['P_Value']:.4f}")
        
        # Baseline comparison
        print("\nBASELINE COMPARISON:")
        print("-" * 70)
        dummy_rmse = self.baselines['dummy']['RMSE']
        best_rmse = self.results_df['Test_RMSE'].min()
        improvement = 100 * (dummy_rmse - best_rmse) / dummy_rmse
        
        print(f"Dummy Mean RMSE:  {dummy_rmse:.2f}")
        print(f"Best Model RMSE:  {best_rmse:.2f}")
        print(f"Improvement:      {improvement:.1f}%")
        
        return self
    
    def step7_uncertainty_and_aoa(self):
        """Step 7: Uncertainty quantification + AOA analysis.
    
        Computes:
        - Bootstrap confidence intervals (2.5-97.5%)
        - Area of Applicability (Delaunay triangulation PCA-2D)
        - Interpolative % (inside training hull ✅)
        - Extrapolative % (outside hull ⚠️)
        - Statistical significance (t-test vs null)
        
        Generates high-res PDF: applicability_domain.pdf
        """
        print("\n" + "█"*75)
        print("█" + " STEP 7: UNCERTAINTY QUANTIFICATION & AOA ANALYSIS ".center(73) + "█")
        print("█"*75)
        
        # Use best model
        best_idx = self.results_df['Test_R2'].idxmax()
        best_result = self.model_results[best_idx]
        
        print(f"\nBest Model: {best_result['algorithm']}")
        
        # Bootstrap CIs already calculated, display
        boot = best_result['bootstrap']
        print("\nBootstrap Confidence Intervals (100 samples):")
        print("Sample predictions with 95% CI:")
        for i in range(min(3, len(self.X_test))):
            print(f"  Sample {i}: {boot['median'][i]:.1f}% [95% CI: {boot['lower_95'][i]:.1f}-{boot['upper_95'][i]:.1f}%]")
        
        # AOA
        aoa = best_result['aoa']
        print(f"\nArea of Applicability (Convex Hull, PCA-2D):")
        print(f"  Interpolative (inside): {aoa['pct_interpolative']:.1f}%")
        print(f"  Extrapolative (outside): {aoa['pct_extrapolative']:.1f}%")
        
        return best_result
    
    def run_complete_analysis(self, method='consensus', n_features=20):
        """Execute full 7-step QSPR pipeline.
    
        Wrapper for steps 1-7. Handles multi-config runs automatically.
        
        Args:
            method (str): Feature selection method
            nfeatures (int): Target feature count
        
        Returns:
            self: Completed analysis with all results
        """
        
        
        print("\n" + "╔" + "═"*73 + "╗")
        print("║" + " ADVANCED QSPR ANALYSIS - COMPLETE PIPELINE ".center(73) + "║")
        print("║" + " With CircuS Descriptors & Comprehensive Validation ".center(73) + "║")
        print("║" + " Including 7 ML Models with Hyperparameter Optimization ".center(73) + "║")
        print("╚" + "═"*73 + "╝")
        
        self.step1_load_and_prepare_data()
        self.step2_feature_selection(method=method, n_features=n_features)
        self.step3_baseline_comparison()
        self.step4_hyperparameter_optimization(['RandomForestRegressor', 'XGBoost', 'GradientBoosting', 'Ridge', 'DecisionTree', 'KNN', 'SVR'])
        self.step5_train_models(['RandomForestRegressor', 'XGBoost', 'GradientBoosting', 'Ridge', 'DecisionTree', 'KNN', 'SVR'])
        self.step6_compile_results()
        self.step7_uncertainty_and_aoa()
        
        return self
    
    def export_results(self, output_file='QSPR_Results.xlsx'):
        """Export results to Excel"""
        with pd.ExcelWriter(output_file) as writer:
            self.results_df.to_excel(writer, sheet_name='All_Results', index=False)

            # Feature selection results
            self.selected_features.to_excel(writer, sheet_name='Selected_Features', index=False)
            
            # Hyperparameter optimization results
            if self.hyperopt_results:
                hp_data = []
                for algo, result in self.hyperopt_results.items():
                    hp_data.append({
                        'Algorithm': algo,
                        'Best_Params': str(result['best_params']),
                        'CV_RMSE_Best': -1 * result['best_score'],
                    })
                pd.DataFrame(hp_data).to_excel(writer, sheet_name='Hyperparameter_Optimization', index=False)
        
        print(f"\n✓ Results exported to {output_file}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Set up console output logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_path = CONFIG.get('paths.logs')
    log_filename = f"{logs_path}/QSPR_Analysis_{timestamp}.txt"
    
    # Create Results directory if it doesn't exist
    Path(log_filename).parent.mkdir(parents=True, exist_ok=True)
    
    # Redirect stdout to both console and file
    sys.stdout = DualWriter(log_filename)
    sys.stderr = sys.stdout
    
    print(f"Console output saved to: {log_filename}\n")
    
    # =====================================================================
    # MULTI-CONFIG SETUP - DEFINE YOUR CONFIGURATIONS HERE
    # =====================================================================
    desc_config = CONFIG.get('descriptors')
    circus_config = desc_config.get('circus', {})
    include_circus = circus_config.get('enabled', False)
    
    chyline_config = desc_config.get('chyline', {})
    include_chyline = chyline_config.get('enabled', False)

    DATA_CONFIG = {
        'train_csv': '../Data/train.xlsx',
        'test_csv': '../Data/test.xlsx',
        'target_col': 'ee',
        'descriptor_dir': '../Data',
        'include_circus': True,
        'include_chyline': True,
    }
    
    RANDOM_STATES = [42]
    
    FEATURE_SELECTION_CONFIGS = [
        {'method': 'consensus', 'n_features': 10},
        {'method': 'rfe', 'n_features': 2},
        {'method': 'rfe', 'n_features': 3},
        {'method': 'rfe', 'n_features': 4},
        {'method': 'rfe', 'n_features': 5},
        {'method': 'rfe', 'n_features': 6},
        {'method': 'rfe', 'n_features': 7},
        {'method': 'rfe', 'n_features': 8},
        {'method': 'rfe', 'n_features': 9},
        {'method': 'rfe', 'n_features': 10},
    ]
    
    # =====================================================================
    # EXECUTION LOOP
    # =====================================================================
    
    results_summary = []
    total_runs = len(RANDOM_STATES) * len(FEATURE_SELECTION_CONFIGS)
    current_run = 0
    
    print("╔" + "═"*73 + "╗")
    print("║" + " MULTI-CONFIG QSPR ANALYSIS ".center(73) + "║")
    print("║" + f" Total runs: {total_runs} ".center(73) + "║")
    print("║" + f" Random states: {RANDOM_STATES} ".center(73) + "║")
    print("║" + f" Configs per RS: {len(FEATURE_SELECTION_CONFIGS)} ".center(73) + "║")
    print("╚" + "═"*73 + "╝\n")
    
    # Outer loop: Random states
    for random_state in RANDOM_STATES:
        
        # Inner loop: Feature selection configurations
        for config in FEATURE_SELECTION_CONFIGS:
            current_run += 1
            
            method = config['method']
            n_features = config['n_features']
            
            print("\n" + "▓"*75)
            print(f"RUN {current_run}/{total_runs}: RS={random_state} | Method={method} | Features={n_features}")
            print("▓"*75)
            
            try:
                # Create analysis instance with current random state
                analysis = AdvancedQSPRAnalysis()
                analysis.current_method = method
                analysis.current_nfeatures = n_features
                analysis.random_state = 42
        # ===========================
                # Run complete analysis with current configuration
                analysis.run_complete_analysis(
                    method=method,          # ← VARIES per inner loop
                    n_features=n_features   # ← VARIES per inner loop
                )
                
                # Generate output filename with all parameters
                output_filename = f'QSPR_Results_RS{random_state}_{method}_{n_features}.xlsx'
                output_file = f'../Results/{output_filename}'
                
                # Export results
                analysis.export_results(output_file)
                
                # Extract best model results for summary
                results_df = analysis.results_df
                best_row = results_df.nsmallest(1, 'Test_RMSE').iloc[0]
                
                # Store summary for final report
                summary = {
                    'Run': current_run,
                    'Random_State': random_state,
                    'Method': method,
                    'N_Features': n_features,
                    'Best_Algorithm': best_row['Algorithm'],
                    'Best_Test_R2': best_row['Test_R2'],
                    'Best_Test_RMSE': best_row['Test_RMSE'],
                    'CV_RMSE_Mean': best_row['CV_RMSE_Mean'],
                    'CV_RMSE_Std': best_row['CV_RMSE_Std'],
                    'CV_R2_Mean': best_row['CV_R2_Mean'],
                    'P_Value': best_row['P_Value'],
                    'Significant': best_row['Significant'],
                    'Status': 'SUCCESS',
                    'Output_File': output_filename
                }
                
                results_summary.append(summary)
                
                # Console feedback
                print(f"✓ COMPLETED")
                print(f"  Best model: {best_row['Algorithm']}")
                print(f"  Test R²: {best_row['Test_R2']:.4f}")
                print(f"  Test RMSE: {best_row['Test_RMSE']:.2f}")
                print(f"  File: {output_filename}")
                
            except Exception as e:
                print(f"✗ ERROR in run {current_run}")
                print(f"  Error message: {str(e)}")
                import traceback
                traceback.print_exc()
                
                # Store failed run summary
                summary = {
                    'Run': current_run,
                    'Random_State': random_state,
                    'Method': method,
                    'N_Features': n_features,
                    'Best_Algorithm': 'ERROR',
                    'Best_Test_R2': np.nan,
                    'Best_Test_RMSE': np.nan,
                    'CV_RMSE_Mean': np.nan,
                    'CV_RMSE_Std': np.nan,
                    'CV_R2_Mean': np.nan,
                    'P_Value': np.nan,
                    'Significant': False,
                    'Status': 'FAILED',
                    'Output_File': ''
                }
                
                results_summary.append(summary)
    
    # =====================================================================
    # FINAL REPORT AND CLEANUP
    # =====================================================================
    
    print("\n" + "╔" + "═"*73 + "╗")
    print("║" + " ANALYSIS COMPLETE ".center(73) + "║")
    print("╚" + "═"*73 + "╝\n")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(results_summary)
    
    # Save summary to Excel
    summary_path = CONFIG.get('paths.logs')
    summary_file = f'{logs_path}/QSPR_Summary_Multi_Config_{timestamp}.xlsx'
    summary_df.to_excel(summary_file, index=False)
    
    # Print summary table
    print("═"*75)
    print("ANALYSIS SUMMARY TABLE")
    print("═"*75)
    print(summary_df.to_string(index=False))
    print("═"*75)
    
    # Print statistics
    successful_runs = len([s for s in results_summary if s['Status'] == 'SUCCESS'])
    failed_runs = len([s for s in results_summary if s['Status'] == 'FAILED'])
    
    print(f"\n✓ SUCCESSFUL RUNS: {successful_runs}/{total_runs}")
    print(f"✗ FAILED RUNS: {failed_runs}/{total_runs}")
    
    if successful_runs > 0:
        # Find best overall result
        successful_df = summary_df[summary_df['Status'] == 'SUCCESS']
        best_overall_idx = successful_df['Best_Test_RMSE'].idxmin()
        best_overall = successful_df.loc[best_overall_idx]
        
        print(f"\nBEST OVERALL RESULT:")
        print(f"  Run: {best_overall['Run']}")
        print(f"  Random State: {best_overall['Random_State']}")
        print(f"  Method: {best_overall['Method']}")
        print(f"  N_Features: {best_overall['N_Features']}")
        print(f"  Algorithm: {best_overall['Best_Algorithm']}")
        print(f"  Test R²: {best_overall['Best_Test_R2']:.4f}")
        print(f"  Test RMSE: {best_overall['Best_Test_RMSE']:.2f}")
        print(f"  CV RMSE: {best_overall['CV_RMSE_Mean']:.2f} ± {best_overall['CV_RMSE_Std']:.2f}")
        print(f"  File: {best_overall['Output_File']}")
    
    # Print file locations
    print(f"\n" + "═"*75)
    print("OUTPUT FILES GENERATED:")
    print("═"*75)
    print(f"✓ Individual results: ../Results/QSPR_Results_RS*.xlsx ({successful_runs} files)")
    print(f"✓ Summary file: {summary_file}")
    print(f"✓ Log file: {log_filename}")
    print("═"*75)
    
    # Close the log file
    if isinstance(sys.stdout, DualWriter):
        sys.stdout.close()

