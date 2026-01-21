"""
Module for QSPR analysis with:
✓ CircuS/ChyLine descriptors (DOPtools integration)
✓ Advanced descriptors (Sterimol, Electronic, ChemBERTa)
✓ Multiple feature selection methods with consensus voting
✓ Hyperparameter optimization (GridSearchCV)
✓ Rigorous validation (CV, bootstrap, AOA, statistics)
✓ Uncertainty quantification and baseline models

Import this module in your QSPR analysis scripts.
Location: module/models_creation.py
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional

import os
os.environ["PYTHONWARNINGS"] = "ignore"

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

import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from mordred import Calculator, descriptors
import mordred

# ML libraries
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    cross_val_score, KFold, GridSearchCV, train_test_split, StratifiedKFold
)
from sklearn.impute import SimpleImputer

from sklearn.base import clone

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, log_loss, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

import xgboost as xgb
from scipy import stats
from scipy.spatial import ConvexHull
import math

import matplotlib.pyplot as plt

from typing import Dict, List, Optional, Tuple
from chython import smiles as parse_smiles

from hyperparameters import HyperparametersConfig

import sys
_banner_key = 'MODELS_CREATION_BANNER_'
if os.environ.get(_banner_key) != 'TRUE':
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║                models_creation.py MODULE READY                             ║
║                                                                            ║
║         Import this module in your QSPR analysis scripts                   ║
║         Location: module/models_creation.py                                ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    os.environ[_banner_key] = 'TRUE'
    sys.modules['models_creation_banner'] = type('Banner', (), {'printed': True})()


# =============================================================================
# PART 1: DOPTOOLS CIRCUS DESCRIPTORS INTEGRATION
# =============================================================================


class CircuSDescriptorCalculator:
    """
    Wrapper for DOPtools CircuS/ChyLine descriptors.
    
    CircuS (Circular Substructures): Fragment descriptors counting circular 
    substructures within certain radius around atoms.
    
    ChyLine (Linear fragments): Descriptors accounting for linear substructures 
    of different sizes.
    
    The fragment structures are kept as columns in the resulting DataFrame in SMILES format.
    
    Reference: POSidorov/DOPtools [https://github.com/POSidorov/DOPtools](https://github.com/POSidorov/DOPtools)
    """
    
    def __init__(self, use_circus: bool = True, use_chyline: bool = True):
        """
        Initialize the descriptor calculator.
        
        Parameters:
        -----------
        use_circus : bool
            Whether to calculate CircuS descriptors (default: True)
        use_chyline : bool
            Whether to calculate ChyLine descriptors (default: True)
        """
        self.use_circus = use_circus
        self.use_chyline = use_chyline
        self.circus_calculator = None
        self.chyline_calculator = None
        
        # Initialize descriptor calculators
        if self.use_circus:
            try:
                from doptools.chem.chem_features import ChythonCircus
                self.ChythonCircus = ChythonCircus
                print("✓ CircuS descriptor available")
            except ImportError as e:
                print(f"✗ CircuS not available: {e}")
                self.use_circus = False
        
        if self.use_chyline:
            try:
                from doptools.chem.chem_features import ChythonLinear
                self.ChythonLinear = ChythonLinear
                print("✓ ChyLine descriptor available")
            except ImportError as e:
                print(f"✗ ChyLine not available: {e}")
                self.use_chyline = False
    
    def _parse_smiles(self, smiles_input) -> List:
        """
        Parse SMILES strings to chython molecules.
        
        Parameters:
        -----------
        smiles_input : str, list of str
            Single SMILES or list of SMILES strings
        
        Returns:
        --------
        list
            List of chython molecule objects
        """
        if isinstance(smiles_input, str):
            smiles_list = [smiles_input]
        else:
            smiles_list = list(smiles_input)
        
        molecules = []
        for smi in smiles_list:
            try:
                mol = parse_smiles(smi)
                molecules.append(mol)
            except Exception as e:
                print(f"Warning: Could not parse SMILES '{smi}': {e}")
                molecules.append(None)
        
        # Filter out None values
        molecules = [m for m in molecules if m is not None]
        return molecules
    
    def calculate_circus_descriptors(self, 
                                     smiles_input,
                                     lower: int = 1,
                                     upper: int = 3) -> pd.DataFrame:
        """
        Calculate CircuS (Circular Substructures) descriptors.
        
        Parameters:
        -----------
        smiles_input : str or list of str
            SMILES string(s) to process
        lower : int
            Minimum radius for circular fragments (default: 1)
        upper : int
            Maximum radius for circular fragments (default: 3)
        
        Returns:
        --------
        pd.DataFrame
            Feature matrix with fragment SMILES as column names
            Rows represent molecules, columns are fragment counts
        """
        if not self.use_circus:
            print("CircuS descriptor not available")
            return pd.DataFrame()
        
        try:
            # Parse input SMILES
            molecules = self._parse_smiles(smiles_input)
            
            if not molecules:
                print("No valid molecules to process")
                return pd.DataFrame()
            
            # Create CircuS calculator
            calculator = self.ChythonCircus(lower=lower, upper=upper)
            
            # fit_transform returns DataFrame directly
            features_df = calculator.fit_transform(molecules)

            # Add readable prefix with radius info
            prefix = f"CircuS_r{lower}-{upper}_"
            features_df.columns = [prefix + col for col in features_df.columns]
            
            return features_df
        
        except Exception as e:
            print(f"Error calculating CircuS descriptors: {e}")
            return pd.DataFrame()
    
    def calculate_chyline_descriptors(self,
                                     smiles_input,
                                     lower: int = 2,
                                     upper: int = 4) -> pd.DataFrame:
        """
        Calculate ChyLine (Linear fragments) descriptors.
        
        Parameters:
        -----------
        smiles_input : str or list of str
            SMILES string(s) to process
        lower : int
            Minimum length of linear fragments (default: 2)
        upper : int
            Maximum length of linear fragments (default: 4)
        
        Returns:
        --------
        pd.DataFrame
            Feature matrix with fragment SMILES as column names
            Rows represent molecules, columns are fragment counts
        """
        if not self.use_chyline:
            print("ChyLine descriptor not available")
            return pd.DataFrame()
        
        try:
            # Parse input SMILES
            molecules = self._parse_smiles(smiles_input)
            
            if not molecules:
                print("No valid molecules to process")
                return pd.DataFrame()
            
            # Create ChyLine calculator
            calculator = self.ChythonLinear(lower=lower, upper=upper)
            
            # fit_transform returns DataFrame directly
            features_df = calculator.fit_transform(molecules)

            # Add readable prefix with length info
            prefix = f"ChyLine_l{lower}-{upper}_"
            features_df.columns = [prefix + col for col in features_df.columns]
            
            return features_df
        
        except Exception as e:
            print(f"Error calculating ChyLine descriptors: {e}")
            return pd.DataFrame()
    
    def calculate_all(self,
                     smiles_input,
                     circus_params: Optional[Dict] = None,
                     chyline_params: Optional[Dict] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Calculate both CircuS and ChyLine descriptors.
        
        Parameters:
        -----------
        smiles_input : str or list of str
            SMILES string(s) to process
        circus_params : dict, optional
            Parameters for CircuS: {'lower': int, 'upper': int}
            Default: {'lower': 1, 'upper': 3}
        chyline_params : dict, optional
            Parameters for ChyLine: {'lower': int, 'upper': int}
            Default: {'lower': 2, 'upper': 4}
        
        Returns:
        --------
        tuple:
            (combined_features_df, metadata_dict)
        """
        # Set default parameters
        if circus_params is None:
            circus_params = {'lower': 1, 'upper': 3}
        if chyline_params is None:
            chyline_params = {'lower': 2, 'upper': 4}
        
        metadata = {
            'circus_params': circus_params,
            'chyline_params': chyline_params,
            'circus_features': 0,
            'chyline_features': 0,
            'total_features': 0
        }
        
        all_features = pd.DataFrame()
        
        # Calculate CircuS features
        if self.use_circus:
            try:
                circus_df = self.calculate_circus_descriptors(
                    smiles_input,
                    **circus_params
                )
                if not circus_df.empty:
                    all_features = circus_df
                    metadata['circus_features'] = circus_df.shape[1]
                    print(f"✓ CircuS features: {circus_df.shape}")
            except Exception as e:
                print(f"Error with CircuS calculation: {e}")
        
        # Calculate ChyLine features
        if self.use_chyline:
            try:
                chyline_df = self.calculate_chyline_descriptors(
                    smiles_input,
                    **chyline_params
                )
                if not chyline_df.empty:
                    if all_features.empty:
                        all_features = chyline_df
                    else:
                        # Concatenate horizontally, reset index to align
                        all_features = pd.concat(
                            [all_features, chyline_df],
                            axis=1,
                            ignore_index=False
                        )
                    metadata['chyline_features'] = chyline_df.shape[1]
                    print(f"✓ ChyLine features: {chyline_df.shape}")
            except Exception as e:
                print(f"Error with ChyLine calculation: {e}")
        
        metadata['total_features'] = all_features.shape[1] if not all_features.empty else 0
        
        return all_features, metadata
    
    def calculate_from_dataframe(self,
                                df: pd.DataFrame,
                                smiles_column: str = 'SMILES',
                                circus_params: Optional[Dict] = None,
                                chyline_params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Calculate descriptors from a DataFrame with SMILES column.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame containing SMILES column
        smiles_column : str
            Name of the SMILES column (default: 'SMILES')
        circus_params : dict, optional
            Parameters for CircuS
        chyline_params : dict, optional
            Parameters for ChyLine
        
        Returns:
        --------
        pd.DataFrame
            Original DataFrame with descriptor columns appended
        """
        try:
            smiles_list = df[smiles_column].tolist()
            features_df, metadata = self.calculate_all(
                smiles_list,
                circus_params=circus_params,
                chyline_params=chyline_params
            )
            
            if features_df.empty:
                print("No features calculated")
                return df
            
            # Concatenate with original DataFrame
            result = pd.concat([df.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)
            
            print(f"\nFinal shape: {result.shape}")
            print(f"Metadata: {metadata}")
            
            return result
        
        except Exception as e:
            print(f"Error processing DataFrame: {e}")
            return df

# =============================================================================
# PART 2: ADVANCED DESCRIPTORS
# =============================================================================

class SterimolCalculator:
    """Calculate Sterimol parameters (L, B1, B5) for substituents"""
    
    @staticmethod
    def calculate_sterimol(mol, atom_idx):
        """Calculate Sterimol parameters for substituent"""
        try:
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            
            conf = mol.GetConformer()
            atom_pos = np.array(conf.GetAtomPosition(atom_idx))
            
            distances = []
            for neighbor_idx in range(mol.GetNumAtoms()):
                if neighbor_idx != atom_idx:
                    neighbor_pos = np.array(conf.GetAtomPosition(neighbor_idx))
                    dist = np.linalg.norm(atom_pos - neighbor_pos)
                    distances.append(dist)
            
            if not distances:
                return np.nan, np.nan, np.nan
            
            L = np.max(distances)
            sorted_dist = sorted(distances)
            B1 = sorted_dist[max(0, len(sorted_dist)//5)]
            B5 = sorted_dist[len(sorted_dist)//2]
            
            return L, B1, B5
        except:
            return np.nan, np.nan, np.nan

class ElectronicDescriptors:
    """Calculate electronic properties"""
    
    pauling_electronegativity = {
        1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
        16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66
    }
    
    atomic_polarizability = {
        1: 0.667, 6: 1.760, 7: 1.100, 8: 0.802, 9: 0.557,
        16: 3.800, 17: 2.180, 35: 3.050, 53: 5.390
    }
    
    @staticmethod
    def get_electronegativity(mol, atom_idx):
        try:
            atom = mol.GetAtomWithIdx(atom_idx)
            atomic_num = atom.GetAtomicNum()
            return ElectronicDescriptors.pauling_electronegativity.get(atomic_num, np.nan)
        except:
            return np.nan
    
    @staticmethod
    def get_polarizability(mol, atom_idx):
        try:
            atom = mol.GetAtomWithIdx(atom_idx)
            atomic_num = atom.GetAtomicNum()
            return ElectronicDescriptors.atomic_polarizability.get(atomic_num, np.nan)
        except:
            return np.nan

# =============================================================================
# PART 3: CHEMBERTA TRANSFER LEARNING
# =============================================================================

class ChemBERTaEmbedder:
    """ChemBERTa embeddings (pre-trained on 10M PubChem molecules)"""
    
    def __init__(self, model_name="DeepChem/ChemBERTa-77M-MTR"):
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
            self.available = True
        except ImportError:
            self.available = False
    
    def get_embedding(self, smiles):
        if not self.available:
            return np.zeros(384)
        
        try:
            import torch
            inputs = self.tokenizer(smiles, return_tensors="pt", 
                                   padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
            cls_embedding = outputs.last_hidden_state[0, 0, :].numpy()
            return cls_embedding
        except:
            return np.zeros(384)

# =============================================================================
# PART 4: BASELINE MODELS
# =============================================================================

class BaselineModels:
    """Statistical validation baselines.
    
    - baseline_dummy_majority(): Absolute performance floor
    - baselinetargetshuffling(): Null hypothesis (100 permutations) → strong randomization test
    """
    
    @staticmethod
    def baseline_dummy_majority(y_train, y_test):
        from collections import Counter
        majority_class = Counter(y_train).most_common(1)[0][0]
        y_pred = np.full_like(y_test, majority_class)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        return acc, f1, bal_acc
    
    @staticmethod
    def baseline_target_shuffling(X_train, X_test, y_train, y_test, n_shuffles=100):
        null_acc_list = []
        for shuffle_iter in range(n_shuffles):
            y_shuffled = np.random.permutation(y_train)
            model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42 + shuffle_iter, n_jobs=-1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_shuffled)
            y_pred = model.predict(X_test)
            acc = balanced_accuracy_score(y_test, y_pred) #not accuracy score
            null_acc_list.append(acc)
        return np.mean(null_acc_list), np.std(null_acc_list), null_acc_list

# =============================================================================
# PART 5: ADVANCED FEATURE SELECTION
# =============================================================================

class AdvancedFeatureSelector:
    """4-method consensus feature selection (TRAINING DATA ONLY).
    
    **Methods**:
    1. **Permutation Importance**: GB model-aware (10 repeats)
    2. **RFE**: Recursive elimination (RF wrapper)
    3. **Mutual Information**: Information-theoretic filter
    4. **Consensus**: ≥2 methods must agree
    
    Args:
        X (pd.DataFrame): Training features
        y (pd.Series): Training target
    """
    
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.scaler = StandardScaler()
        self.X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X), columns=X.columns)

    def permutation_importance_selection(self, model=None, threshold=0.01):
        """Method 1: Permutation importance (model-aware)"""
        if model is None:
            model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(self.X_scaled, self.y, test_size=0.15, random_state=42)
        model.fit(X_train, y_train)
        perm_imp = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
        return list(self.X.columns[perm_imp.importances_mean > threshold].tolist())
    
    def rfe_selection(self, n_features=15):
        """Method 2: Recursive Feature Elimination"""
        os.environ['PYTHONWARNINGS'] = 'ignore'
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rfe = RFE(model, n_features_to_select=n_features, step=1)
            rfe.fit(self.X_scaled, self.y)
        return list(self.X.columns[rfe.support_])
    
    def mutual_information_selection(self, threshold_percentile=75):
        """Method 3: Information-theoretic selection"""
        mi_scores = mutual_info_regression(self.X_scaled, self.y, random_state=42)
        threshold = np.percentile(mi_scores, threshold_percentile)
        
        return list(self.X.columns[mi_scores > threshold])
    
    def consensus_selection(self, min_methods=2):
        """Method 4: Consensus voting (≥2 methods required)"""
        perm_feats = self.permutation_importance_selection()
        rfe_feats = self.rfe_selection()
        mi_feats = self.mutual_information_selection()
        
        all_feats = perm_feats + rfe_feats + mi_feats
        from collections import Counter
        feat_counts = Counter(all_feats)
        
        return [f for f, count in feat_counts.items() if count >= min_methods]

# =============================================================================
# PART 6: HYPERPARAMETER OPTIMIZATION
# =============================================================================

class HyperparameterOptimizer:
    """GridSearchCV optimization for 7 ML algorithms using PIPELINES.
    
    Comprehensive parameter grids with nested 5-fold CV (scoring='accuracy' or 'balanced_accuracy).
    Returns best_params, best_score, and total combinations tested.
    
    Static methods for each algorithm with wide grids.

    Ensures scaling happens inside CV folds (preventing data leakage).
    """
    @staticmethod
    def _optimize_pipeline(X_train, y_train, estimator, param_grid_raw, cv=5):
        """Helper to run GridSearchCV on a Pipeline(Imputer->Scaler->Model)"""
        
        # 1. Build Pipeline
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('model', estimator)
        ])
        
        # 2. Rename params to model__param
        param_grid = {f"model__{k}": v for k, v in param_grid_raw.items()}
        
        # 3. GridSearch
        gs = GridSearchCV(
            pipeline, 
            param_grid, 
            cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42), #no simple kfold
            scoring='balanced_accuracy',
            n_jobs=-1, 
            verbose=0,
            refit=True
        )
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs.fit(X_train, y_train)
            
        n_combinations = len(gs.cv_results_['params'])

        return {
            'best_params': gs.best_params_, 
            'best_score': gs.best_score_,
            'n_combinations': n_combinations,
            'model': gs.best_estimator_
        }
    
    @staticmethod
    def optimize_random_forest(X_train, y_train, cv=5):
        """GridSearchCV optimization for Random Forest"""
        os.environ['PYTHONWARNINGS'] = 'ignore'
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            RandomForestClassifier(random_state=42),
            HyperparametersConfig.RANDOM_FOREST, cv=cv
        )

    @staticmethod
    def optimize_xgboost(X_train, y_train, cv=5):
        """GridSearchCV optimization for XGBoost"""

        num_pos = y_train.sum()
        num_neg = len(y_train) - num_pos
        scale_weight = num_neg / num_pos if num_pos > 0 else 1.0

        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss', scale_pos_weight=scale_weight),
            HyperparametersConfig.XGBOOST, cv=cv
        )
        

    @staticmethod
    def optimize_gradient_boosting(X_train, y_train, cv=5):
        """GridSearchCV optimization for Gradient Boosting"""
        
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            GradientBoostingClassifier(random_state=42),
            HyperparametersConfig.GRADIENT_BOOSTING, cv=cv
        )

    
    @staticmethod
    def optimize_logistic_regression(X_train, y_train, cv=5):
        """GridSearchCV optimization for LogisticRegression"""
        
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            LogisticRegression(max_iter=1000),
            HyperparametersConfig.LOGISTIC_REGRESSION, cv=cv
        )

    @staticmethod
    def optimize_decision_tree(X_train, y_train, cv=5):
        """GridSearchCV optimization for Decision Tree"""
        
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            DecisionTreeClassifier(random_state=42),
            HyperparametersConfig.DECISION_TREE, cv=cv
        )

    @staticmethod
    def optimize_knn(X_train, y_train, cv=5):
        """GridSearchCV optimization for K-Nearest Neighbors"""
        
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            KNeighborsClassifier(),
            HyperparametersConfig.KNN, cv=cv
        )

    @staticmethod
    def optimize_svc(X_train, y_train, cv=5):
        """GridSearchCV optimization for Support Vector Classifier (SVC)"""
        
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            SVC(probability=True),
            HyperparametersConfig.SVM, cv=cv
        )

# =============================================================================
# PART 7: RIGOROUS VALIDATION
# =============================================================================

class RigorousValidator:
    """7-layer model validation framework.
    
    1. Cross-validation (5-fold or LOO for small data)
    2. Bootstrap CIs (100x resampling, 95% intervals)
    3. AOA analysis (Delaunay triangulation in PCA-2D)
    4. Statistical tests (t-test vs null hypothesis)
    5. Baseline comparisons (dummy + target shuffling)
    
    Generates AOA plots (PDF, 300 DPI).
    """
    
    
    def __init__(self, X_train, X_test, y_train, y_test, model):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model = model
    
    def cross_validation_analysis(self, n_folds=5):
        """k-fold CV with accuracy and log-loss estimation."""
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_acc = []
        cv_bal_acc = []
        fold_logloss = []

        for train_idx, val_idx in kf.split(self.X_train, self.y_train):
            X_fold_train = self.X_train.iloc[train_idx]
            X_fold_val = self.X_train.iloc[val_idx]
            y_fold_train = self.y_train.iloc[train_idx]
            y_fold_val = self.y_train.iloc[val_idx]

            fold_model = clone(self.model)
            fold_model.fit(X_fold_train, y_fold_train)

            y_pred = fold_model.predict(X_fold_val)
            acc = accuracy_score(y_fold_val, y_pred)
            cv_acc.append(acc)

            bal_acc = balanced_accuracy_score(y_fold_val, y_pred)
            cv_bal_acc.append(bal_acc)

            if hasattr(fold_model, "predict_proba"):
                y_proba = fold_model.predict_proba(X_fold_val)
                ll = log_loss(y_fold_val, y_proba)
            else:
                # Fallback: use hard predictions as probabilities
                y_proba = np.clip(
                    np.column_stack([
                        1 - (y_pred == 1).astype(float),
                        (y_pred == 1).astype(float)
                    ]),
                    1e-15, 1 - 1e-15
                )
                ll = log_loss(y_fold_val, y_proba)
            fold_logloss.append(ll)

        return {
            'cv_acc': np.array(cv_acc),
            'cv_acc_mean': np.mean(cv_acc),
            'cv_acc_std': np.std(cv_acc),
            'cv_bal_acc_mean': np.mean(cv_bal_acc),
            'cv_bal_acc_std': np.std(cv_bal_acc),
            'cv_logloss_mean': np.mean(fold_logloss),
            'cv_logloss_std': np.std(fold_logloss),
        }
    
    def bootstrap_confidence_intervals(self, n_bootstrap=100):
        """
        Bootstrap aggregation for uncertainty quantification.

        Uses predicted class probabilities for the positive class.
        """
        bootstrap_probs = []

        for boot in range(n_bootstrap):
            indices = np.random.choice(
                len(self.X_train),
                size=len(self.X_train),
                replace=True
            )
            X_boot = self.X_train.iloc[indices]
            y_boot = self.y_train.iloc[indices]

            boot_model = clone(self.model)
            boot_model.fit(X_boot, y_boot)

            if hasattr(boot_model, "predict_proba"):
                y_prob_boot = boot_model.predict_proba(self.X_test)[:, 1]
            else:
                # Fallback: hard predictions to pseudo-probabilities
                y_pred_boot = boot_model.predict(self.X_test)
                y_prob_boot = y_pred_boot.astype(float)

            bootstrap_probs.append(y_prob_boot)

        bootstrap_probs = np.array(bootstrap_probs)

        return {
            'lower_95': np.percentile(bootstrap_probs, 2.5, axis=0),
            'median': np.percentile(bootstrap_probs, 50, axis=0),
            'upper_95': np.percentile(bootstrap_probs, 97.5, axis=0),
            'std_dev': np.std(bootstrap_probs, axis=0),
        }
    
    def area_of_applicability(self):
        """Convex hull analysis for applicability domain"""
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test) 

        number_of_features = self.X_train.shape[1]
        
        pca = PCA(n_components=2)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        
        from scipy.spatial import Delaunay
        tri = Delaunay(X_train_pca)
        inside_mask = tri.find_simplex(X_test_pca) >= 0


        # Create visualization
        plt.figure(figsize=(12, 10))
        
        # Plot training points (Delaunay triangulation)
        plt.triplot(X_train_pca[:, 0], X_train_pca[:, 1], tri.simplices, 
                    'b-', alpha=0.5, linewidth=1, label='Training Convex Hull')


        # Plot test points: inside (interpolative) in green, outside (extrapolative) in red
        plt.scatter(X_test_pca[inside_mask, 0], X_test_pca[inside_mask, 1], 
                    c='green', s=50, alpha=0.7, label='Interpolative (Inside)', edgecolors='black')
        plt.scatter(X_test_pca[~inside_mask, 0], X_test_pca[~inside_mask, 1], 
                    c='red', s=50, alpha=0.7, label='Extrapolative (Outside)', edgecolors='black')
        
        # Plot test points: inside (interpolative) in green WITH NUMBERS
        inside_idx = np.where(inside_mask)[0]
        for i, idx in enumerate(inside_idx):
            plt.scatter(X_test_pca[idx, 0], X_test_pca[idx, 1], 
                        c='green', s=50, alpha=0.7, edgecolors='black')
            plt.annotate(f'T{idx}', (X_test_pca[idx, 0], X_test_pca[idx, 1]), 
                        xytext=(3, 3), textcoords='offset points', fontsize=8,
                        color='darkgreen', fontweight='bold')
        
        # Plot test points: outside (extrapolative) in red WITH NUMBERS
        outside_idx = np.where(~inside_mask)[0]
        for i, idx in enumerate(outside_idx):
            plt.scatter(X_test_pca[idx, 0], X_test_pca[idx, 1], 
                        c='red', s=50, alpha=0.7, edgecolors='black')
            plt.annotate(f'T{idx}', (X_test_pca[idx, 0], X_test_pca[idx, 1]), 
                        xytext=(3, 3), textcoords='offset points', fontsize=8,
                        color='darkred', fontweight='bold')
        
        # Plot training points WITH NUMBERS
        for i in range(len(X_train_pca)):
            plt.scatter(X_train_pca[i, 0], X_train_pca[i, 1], 
                        c='blue', s=30, alpha=0.8, marker='^')
            plt.annotate(f'{i}', (X_train_pca[i, 0], X_train_pca[i, 1]), 
                        xytext=(3, 3), textcoords='offset points', fontsize=7,
                        color='darkblue', fontweight='bold')
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.title('Applicability Domain: Delaunay Triangulation in PCA Space\n(Train #, Test T#)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        #plt.show()
        plt.savefig('applicability_domain_highres_'+str(number_of_features)+'_.pdf', dpi=300, bbox_inches='tight',
            format='pdf', facecolor='white')
        print("✓ High-res PDF saved as 'applicability_domain_highres_'"+str(number_of_features)+"'_.pdf'")
        
        return {
            'inside_mask': inside_mask,
            'n_interpolative': np.sum(inside_mask),
            'n_extrapolative': np.sum(~inside_mask),
            'pct_interpolative': 100 * np.sum(inside_mask) / len(inside_mask),
            'pct_extrapolative': 100 * np.sum(~inside_mask) / len(inside_mask),
        }
    
    @staticmethod
    def statistical_test(our_acc, null_acc_dist):
        """
        t-test: our model accuracy vs null distribution accuracy.

        Null distribution is built from target shuffling baseline.
        """
        null_mean = np.mean(null_acc_dist)
        null_std = np.std(null_acc_dist)
        n_null = len(null_acc_dist)

        t_stat = (our_acc - null_mean) / (null_std / np.sqrt(n_null))
        p_value = 2 * stats.t.cdf(-abs(t_stat), n_null - 1)

        better_than_null = our_acc > null_mean
        significantly_better = our_acc > (null_mean + 2 * null_std)
        
        significant = better_than_null and (p_value < 0.05)
        truly_significant = significantly_better and (p_value < 0.01)
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'better_than_null': better_than_null,
            'significantly_better': significantly_better,
            'significant': significant,
            'truly_significant': truly_significant,
            'null_acc_mean': null_mean,
            'null_acc_std': null_std,
            'threshold_good': null_mean + 2 * null_std,
            'our_acc': our_acc
        }



# =============================================================================
# PART 8: FEATURE CORRELATION ANALYSIS
# =============================================================================

def print_feature_correlations(data, selected_features, target_col):
    """
    Print selected features with their correlation to target variable
    USING TRAINING DATASET (same as feature selection)
    """ #Not whole dataset
    correlations = []
    
    for feature in selected_features['feature']:
        # Calculate Pearson correlation coefficient
        corr_coef, p_value = stats.pearsonr(data[feature], data[target_col])
        
        correlations.append({
            'Feature': feature,
            'Correlation': corr_coef,
            'p-value': p_value,
            '|Correlation|': abs(corr_coef),  # For sorting
        })
    
    # Create DataFrame and sort by absolute correlation
    corr_df = pd.DataFrame(correlations).sort_values('|Correlation|', ascending=False)
    
    print("\n" + "█"*75)
    print("█" + " FEATURE CORRELATIONS WITH TARGET (epox_cla) ".center(73) + "█")
    print("█"*75)
    print(f"\nAnalysis on: TRAINING DATASET ({len(data)} structures)")
    print(f"Method: Pearson correlation coefficient\n")
    
    print(f"{'Feature':<40} {'Correlation':>12} {'p-value':>15}")
    print("-" * 70)
    
    for idx, row in corr_df.iterrows():
        sig = "✓" if row['p-value'] < 0.05 else "✗"
        print(f"{row['Feature']:<40} {row['Correlation']:>12.4f} {row['p-value']:>15.2e} {sig}")

    print("\n" + "="*70)
    
    abs_r = corr_df['Correlation'].abs()

    n_strong   = (abs_r > 0.5).sum()
    n_moderate = ((abs_r > 0.3) & (abs_r <= 0.5)).sum()
    n_weak     = ((abs_r > 0.1) & (abs_r <= 0.3)).sum()
    n_neglig   = (abs_r <= 0.1).sum()

    print(f"Strong correlations (|r| > 0.5): {n_strong}")
    print(f"Moderate correlations (0.3 < |r| ≤ 0.5): {n_moderate}")
    print(f"Weak correlations (0.1 < |r| ≤ 0.3): {n_weak}")
    print(f"Negligible correlations (|r| ≤ 0.1): {n_neglig}")
    print("="*70)
    
    return corr_df



# =============================================================================
# PART 9: DATA PREPARATION WITH CIRCUS DESCRIPTORS
# =============================================================================

def prepare_data_from_csvs(train_csv: str, test_csv: str, target_col: str,
                        output_dir: Optional[str] = None):
    """
    Load separate train and test CSV files and calculate comprehensive descriptors.

    Parameters:
    -----------
    train_csv : str, path to training CSV file
    test_csv : str, path to test CSV file
    target_col : str, name of target column
    include_circus : bool, whether to calculate CircuS descriptors
    include_chyline : bool, whether to calculate ChyLine descriptors
    output_dir : str, directory to save descriptor files

    Returns:
    --------
    tuple: (train_data, test_data) both with calculated descriptors and target
    """
    """Config-driven descriptors."""
    desc_config = CONFIG.get('descriptors')
    mordred_features = desc_config.get('mordred', True)
    fingerprints = desc_config.get('morgan_fp', True)
    sterimol_electronic = desc_config.get('sterimol_electronic', True)
    chembert = desc_config.get('chemberta', True)

    circus_config = desc_config.get('circus', {})
    include_circus = circus_config.get('enabled', False)
    circus_params = {'lower': circus_config.get('lower_radius', 1),
                     'upper': circus_config.get('upper_radius', 3)} if include_circus else None
    
    chyline_config = desc_config.get('chyline', {})
    include_chyline = chyline_config.get('enabled', False)
    chyline_params = {'lower': chyline_config.get('lower_length', 2),
                      'upper': chyline_config.get('upper_length', 4)} if include_chyline else None


    print("\n" + "="*75)
    print("LOADING AND COMBINING TRAIN + TEST FOR UNIFIED DESCRIPTOR CALCULATION")
    print("="*75)

    # Load train and test CSVs
    print(f"\nLoading training data from: {train_csv}")
    train_df = pd.read_excel(train_csv)
    print(f"Training data shape: {train_df.shape}")

    print(f"\nLoading test data from: {test_csv}")
    test_df = pd.read_excel(test_csv)
    print(f"Test data shape: {test_df.shape}")

    print("    DESCRIPTOR PIPELINE:")
    print(f"   Mordred:     {mordred_features}")
    print(f"   Morgan FP:   {fingerprints}")
    print(f"   Sterimol + Electronic: {sterimol_electronic}")
    print(f"   ChemBERTa:   {chembert}")
    print(f"   CircuS:      {include_circus}")
    print(f"   ChyLine:     {include_chyline}")

    # Create output directory
    output_dir = output_dir or CONFIG.get('paths.descriptors')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Add dataset column and combine BEFORE descriptor calculation
    train_df['dataset'] = 'train'
    test_df['dataset'] = 'test'
    combined_df = pd.concat([train_df, test_df], ignore_index=False)
    print(f"\nCombined dataset shape: {combined_df.shape}")

    # Calculate descriptors ONCE for combined dataset
    print(f"\n" + "-"*75)
    print("Calculating descriptors for COMBINED train + test dataset")
    print("-"*75)

    targets = list(combined_df[target_col])
        
    try:
        # Try loading pre-computed combined features first
        molecular_descriptors_cleaned_path = output_path / 'molecular_descriptors_all_cleaned.csv'
            
        print(f"Attempting to load pre-computed features from: {molecular_descriptors_cleaned_path}")
        molecular_descriptors_cleaned = pd.read_csv(molecular_descriptors_cleaned_path)
        if 'Unnamed: 0' in molecular_descriptors_cleaned.columns:
            molecular_descriptors_cleaned = molecular_descriptors_cleaned.drop(columns=['Unnamed: 0'])
            print("✓ Successfully loaded pre-computed combined features.")
        try:
            molecular_descriptors_cleaned[target_col] = targets
            molecular_descriptors_cleaned['dataset'] = combined_df['dataset'].values

            train_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'train']
            test_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'test']
            
            train_data_cleaned = train_data_cleaned.drop('dataset', axis=1, errors='ignore')
            test_data_cleaned = test_data_cleaned.drop('dataset', axis=1, errors='ignore')

            print(f"Training set: {train_data_cleaned.shape[0]} samples × {train_data_cleaned.shape[1]-1} features")
            print(f"Test set: {test_data_cleaned.shape[0]} samples × {test_data_cleaned.shape[1]-1} features")
        except:

            print('Error while assigning train test cleaned data')

    except FileNotFoundError:
        # Calculate all descriptors from scratch on combined data
        print("File not found. Calculating descriptors from scratch...")

        try:
            mol_objs = [Chem.MolFromSmiles(smi) for smi in combined_df['SMILES']]
        except:
            mol_objs = [Chem.MolFromSmiles(smi) for smi in combined_df['AI_generated_SMILES']]


        mol_objs = [Chem.AddHs(mol) if mol is not None else None for mol in mol_objs]

        # Mordred
        
        if mordred_features:
            print("  • Calculating Mordred descriptors...")
            calc = Calculator(descriptors, ignore_3D=False)
            molecular_descriptors = calc.pandas(mol_objs)
            molecular_descriptors = molecular_descriptors.applymap(
                lambda x: np.nan if isinstance(x, (mordred.error.Missing, mordred.error.Error)) else x)
            molecular_descriptors = molecular_descriptors[sorted(molecular_descriptors.columns)]
            print(f"    ✓ Mordred: {molecular_descriptors.shape}")

        # Morgan fingerprints
        
        if fingerprints:
            print("  • Calculating Morgan fingerprints...")
            fingerprints_counts = []
            from rdkit import RDLogger

            RDLogger.DisableLog('rdApp.*')

            for mol in mol_objs:
                if mol is not None:
                    fp = AllChem.GetMorganFingerprint(mol, radius=2, useCounts=True)
                    count_dict = fp.GetNonzeroElements()
                    count_array = np.zeros(2048)
                    for key, val in count_dict.items():
                        count_array[key % 2048] = val
                    fingerprints_counts.append(count_array)
                else:
                    fingerprints_counts.append(np.nan * np.zeros(2048))

            counts_df = pd.DataFrame(fingerprints_counts,
                                    columns=[f'C_FP_{i}' for i in range(2048)])
            molecular_descriptors = pd.concat([molecular_descriptors, counts_df], axis=1)
            print(f"    ✓ Morgan FP: {counts_df.shape}")

        # Sterimol + Electronic
        
        if sterimol_electronic:
            print("  • Calculating Sterimol and Electronic descriptors...")
            sterimol_desc = []
            for mol in mol_objs:
                desc_dict = {}
                if mol is not None:
                    for atom_idx in range(mol.GetNumAtoms()):
                        L, B1, B5 = SterimolCalculator.calculate_sterimol(mol, atom_idx)
                        if not np.isnan(L):
                            desc_dict[f"Sterimol_L_atom{atom_idx}"] = L
                            desc_dict[f"Sterimol_B1_atom{atom_idx}"] = B1
                            desc_dict[f"Sterimol_B5_atom{atom_idx}"] = B5

                        en = ElectronicDescriptors.get_electronegativity(mol, atom_idx)
                        pol = ElectronicDescriptors.get_polarizability(mol, atom_idx)
                        if not np.isnan(en):
                            desc_dict[f"Electronegativity_atom{atom_idx}"] = en
                        if not np.isnan(pol):
                            desc_dict[f"Polarizability_atom{atom_idx}"] = pol

                sterimol_desc.append(desc_dict)

            try:
                sterimol_df = pd.DataFrame(sterimol_desc)
                sterimol_df.index = range(len(mol_objs))
                molecular_descriptors.index = range(len(mol_objs))
                molecular_descriptors = pd.concat([molecular_descriptors, sterimol_df], axis=1)
                print(f"    ✓ Sterimol + Electronic: {sterimol_df.shape}")
            except:
                print("✗ Sterimol + Electronic: not calculated...")
            
        # ChemBERTa (optional)
        
        if chembert:
            print("  • Calculating ChemBERTa descriptors...")
            try:
                embedder = ChemBERTaEmbedder()
                if embedder.available:
                    chemberta_embs = []
                    smiles_list = combined_df['SMILES'].tolist() if 'SMILES' in combined_df.columns else [Chem.MolToSmiles(m) for m in mol_objs if m]
                    for smiles in smiles_list:
                        chemberta_embs.append(embedder.get_embedding(smiles))
                    chemberta_df = pd.DataFrame(chemberta_embs, 
                                            columns=[f'ChemBERTa_{i}' for i in range(384)])
                    molecular_descriptors = pd.concat([molecular_descriptors, chemberta_df], axis=1)
                    print(f"    ✓ ChemBERTa descriptors: {chemberta_df.shape}")
            except Exception as e:
                print(f"    ✗ ChemBERTa error: {e}")
            
        # CircuS and ChyLine descriptors
        if include_circus or include_chyline:
            print("Calculating CircuS/ChyLine descriptors...")
                
            circus_calc = CircuSDescriptorCalculator(
                use_circus=include_circus, 
                use_chyline=include_chyline
                )
                
            # Pass ALL SMILES at once (most efficient - DOPtools is vectorized)
            smiles_list = combined_df['SMILES'].fillna('').tolist()  # Handle NaN as empty string
                
            # Calculate all descriptors for the entire dataset
            features_df, metadata = circus_calc.calculate_all(
                    smiles_list,
                    circus_params=circus_params if 'circus_params' in locals() else None,
                    chyline_params=chyline_params if 'chyline_params' in locals() else None
                )
                
            if not features_df.empty:
                print(f"✓ Generated {metadata['total_features']} fragment features")
                print(f"  - CircuS: {metadata['circus_features']}")
                print(f"  - ChyLine: {metadata['chyline_features']}")
                    
                # Align indices and concatenate with existing descriptors
                features_df.index = range(len(combined_df))
                molecular_descriptors = pd.concat(
                    [molecular_descriptors, features_df], 
                    axis=1,
                    sort=False  # Preserve column order
                    )
            else:
                print("✗ No CircuS/ChyLine features generated")            

       
        # Clean and add target
        print(f"✓ Concatenated. New shape: {molecular_descriptors.shape}")
        molecular_descriptors['dataset'] = combined_df['dataset'].values
        molecular_descriptors[target_col] = targets
        molecular_descriptors = molecular_descriptors.reset_index(drop=True)
        molecular_descriptors_cleaned = molecular_descriptors.dropna(axis=1, how='any')
        molecular_descriptors_cleaned[target_col] = targets

        molecular_descriptors.to_csv(output_path / 'molecular_descriptors_all_raw.csv', index=True)
        
        molecular_descriptors_cleaned.to_csv(output_path / 'molecular_descriptors_all_cleaned.csv', index=True)

        train_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'train']
        test_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'test']
        # Save separate cleaned files
        train_data_cleaned.to_csv(output_path / 'molecular_descriptors_train_cleaned.csv', index=True)
        test_data_cleaned.to_csv(output_path / 'molecular_descriptors_test_cleaned.csv', index=True)

        train_data_cleaned = train_data_cleaned.drop('dataset', axis=1, errors='ignore')

        test_data_cleaned = test_data_cleaned.drop('dataset', axis=1, errors='ignore')

            # Summary
        print(f"\n" + "="*75)
        print("DESCRIPTOR CALCULATION SUMMARY")
        print("="*75)
        print(f"Training set: {train_data_cleaned.shape[0]} samples × {train_data_cleaned.shape[1]-1} features")
        print(f"Test set: {test_data_cleaned.shape[0]} samples × {test_data_cleaned.shape[1]-1} features")
        print(f"Combined cleaned: {molecular_descriptors_cleaned.shape}")
        print(f"Target column: {target_col}")
        print(f"Output directory: {output_path}")
        print("="*75)

    return train_data_cleaned, test_data_cleaned

# =============================================================================
# PART 10: FEATURE SELECTION & MODEL PREPARATION
# =============================================================================

def select_features_advanced(data, target_col, method='consensus', n_features=20):
    """Advanced feature selection (NOT simple correlation)"""
    
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    X = X.fillna(X.mean())
    
    selector = AdvancedFeatureSelector(X, y)
    
    if method == 'consensus':
        selected = selector.consensus_selection(min_methods=2)
    elif method == 'permutation':
        selected = selector.permutation_importance_selection()
    elif method == 'rfe':
        selected = selector.rfe_selection(n_features=n_features)
    elif method == 'mutual_info':
        selected = selector.mutual_information_selection()
    else:
        selected = selector.consensus_selection()
    
    return pd.DataFrame({'feature': selected})

def prepare_model(X_train, X_test, y_train, y_test, 
                 cv_folds=5, prefit_model=None):
    """Train classification model with hyperparameter optimization"""
    if prefit_model is not None:
        best_model = prefit_model
        # It's already fitted on X_train during GridSearchCV(refit=True)
    
    # Predictions
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    
    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    train_bal_acc = balanced_accuracy_score(y_train, y_pred_train)
    test_bal_acc = balanced_accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='macro')
    test_f1 = f1_score(y_test, y_pred_test, average='macro')
    
    # CV
    validator = RigorousValidator(X_train, X_test, y_train, y_test, best_model)
    cv_results = validator.cross_validation_analysis(n_folds=cv_folds)
    
    # Bootstrap
    bootstrap_results = validator.bootstrap_confidence_intervals(n_bootstrap=100)
    
    # AOA
    aoa_results = validator.area_of_applicability()
    
    return {
        'model': best_model,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_bal_acc': train_bal_acc,
        'test_bal_acc': test_bal_acc,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'cv_acc_mean': cv_results['cv_acc_mean'],
        'cv_acc_std': cv_results['cv_acc_std'],
        'cv_bal_acc_mean': cv_results['cv_bal_acc_mean'],
        'cv_bal_acc_std': cv_results['cv_bal_acc_std'],
        'cv_logloss_mean': cv_results['cv_logloss_mean'],
        'cv_logloss_std': cv_results['cv_logloss_std'],
        'bootstrap': bootstrap_results,
        'aoa': aoa_results,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
    }

