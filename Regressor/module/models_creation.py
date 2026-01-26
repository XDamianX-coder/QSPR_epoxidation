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
        #print(f" Config loaded: {self.config_path.absolute()}")
    
    def _find_config(self, config_name: str) -> Path:
        here = Path(__file__).parent / config_name
        if here.exists(): return here
        qspr_dir = Path(__file__).parent.parent / "QSPR" / config_name  
        if qspr_dir.exists(): return qspr_dir
        cwd = Path.cwd() / config_name
        if cwd.exists(): return cwd
        raise FileNotFoundError(f" config.yaml not found near {__file__}")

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
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import (
    cross_val_score, KFold, GridSearchCV, train_test_split
)
from sklearn.impute import SimpleImputer

from sklearn.base import clone

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFECV, f_regression, RFE, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

import xgboost as xgb
from scipy import stats
from scipy.spatial import ConvexHull
import math

from collections import Counter
from sklearn.feature_selection import VarianceThreshold

import matplotlib.pyplot as plt

from typing import Dict, List, Optional, Tuple
from chython import smiles as parse_smiles

from hyperparameters import HyperparametersConfig

try:
    from morfeus import Sterimol
    MORFEUS_AVAILABLE = True
except ImportError:
    MORFEUS_AVAILABLE = False
    print("WARNING: 'morfeus-ml' not installed. Sterimol values will be NaN.")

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
# MOLECULAR DESCRIPTORS
# =============================================================================

# =============================================================================
# DOPTOOLS CIRCUS & CHYLINE DESCRIPTORS INTEGRATION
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
        bad_idx = [i for i, m in enumerate(molecules) if m is None]
        if bad_idx:
                raise ValueError(f"Chython parse failed for {len(bad_idx)} SMILES, indexes: {bad_idx}")
        #molecules = [m for m in molecules if m is not None] #NEW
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
# SUBSTRUCTURE FINDER FOR STERIMOL & ELECTRONIC DESCRIPTORS
# =============================================================================

class EnoneCoreFinder:
    """
    RESPONSIBILITY: 
    1. Find the Enone Core (C=C-C=O).
    2. Identify and Align Substituents (R1, R2).
    Returns a structured dictionary (CoreMap) used by other calculators.
    """
    def __init__(self):
        self.enone_pattern = Chem.MolFromSmarts('[CX3]=[CX3]-[CX3]=[OX1]')

    def get_core_map(self, mol):
        """Returns dict with atom indices for Beta, Alpha, Carbonyl, Oxygen and Substituents."""
        matches = mol.GetSubstructMatches(self.enone_pattern)
        if not matches:
            return None
        
        match = matches[0]
        core = {
            'beta': match[0],
            'alpha': match[1],
            'carbonyl': match[2],
            'oxygen': match[3]
        }
        scaffold_atoms = set(core.values())

        # Helper to find subs
        def get_subs(core_idx):
            atom = mol.GetAtomWithIdx(core_idx)
            subs = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() not in scaffold_atoms]
            # Sort: Heavy first
            subs.sort(key=lambda x: (-mol.GetAtomWithIdx(x).GetAtomicNum(), -mol.GetAtomWithIdx(x).GetMass()))
            return subs

        # Build full map
        core_map = {
            'core_atoms': core,
            'subs': {
                'Beta': get_subs(core['beta']),
                'Alpha': get_subs(core['alpha']),
                'Carbonyl': get_subs(core['carbonyl'])
            }
        }
        return core_map

# =============================================================================
# STERIMOL DESCRIPTORS L, B1, B5 CALCULATOR
# =============================================================================

class SterimolCalculator:
    """
    Calculate Sterimol (L, B1, B5) based on the provided CoreMap.
    """

    def calculate(self, mol, core_map):
        results = {}
        if not core_map:
            return results

        if not MORFEUS_AVAILABLE:
            return results

        for pos_name, subs in core_map['subs'].items():
            anchor_idx = core_map['core_atoms'][pos_name.lower()]

            # R1 (always)
            if len(subs) > 0:
                self._calc_one(mol, subs[0], anchor_idx, f"{pos_name}_R1", results)

            # R2 (only beta carbon atom)
            if pos_name == 'Beta' and len(subs) > 1:
                self._calc_one(mol, subs[1], anchor_idx, f"{pos_name}_R2", results)

        return results

    def _calc_one(self, mol, sub_idx, anchor_idx, prefix, results):
        try:
            # 1. Identify substituent atoms (BFS) - THIS IS KEY
            sub_atoms = set([sub_idx])
            stack = [sub_idx]
            visited = {sub_idx, anchor_idx}  # anchor_idx is blocked!

            while stack:
                curr = stack.pop()
                atom = mol.GetAtomWithIdx(curr)
                for n in atom.GetNeighbors():
                    n_idx = n.GetIdx()
                    if n_idx not in visited:
                        visited.add(n_idx)
                        sub_atoms.add(n_idx)
                        stack.append(n_idx)

            # Add anchor_idx to list (Morfeus needs it as reference point)
            relevant_indices = list(sub_atoms) + [anchor_idx]

            # Get elements and coords ONLY for these atoms
            elements = []
            coordinates = []
            conf = mol.GetConformer()

            # Map old_index -> new_index (for Morfeus)
            idx_map = {old_idx: i+1 for i, old_idx in enumerate(relevant_indices)}  # 1-based for Morfeus

            for idx in relevant_indices:
                atom = mol.GetAtomWithIdx(idx)
                elements.append(atom.GetSymbol())
                pos = conf.GetAtomPosition(idx)
                coordinates.append([pos.x, pos.y, pos.z])

            # New indices for Sterimol
            new_sub_idx = idx_map[sub_idx]
            new_anchor_idx = idx_map[anchor_idx]

            # Call Morfeus on trimmed fragment
            st = Sterimol(elements, coordinates, new_anchor_idx, new_sub_idx)

            results[f"Sterimol_{prefix}_L"] = st.L_value
            results[f"Sterimol_{prefix}_B1"] = st.B_1_value
            results[f"Sterimol_{prefix}_B5"] = st.B_5_value

        except Exception as e:
            results[f"Sterimol_{prefix}_L"] = np.nan
            results[f"Sterimol_{prefix}_B1"] = np.nan
            results[f"Sterimol_{prefix}_B5"] = np.nan

# =============================================================================
# ELECTRONIC DESCRIPTOR CALCULATOR
# =============================================================================

class ElectronicCalculator:
    """
    RESPONSIBILITY: Calculate Electronic props (Gasteiger Charges & Differentials).
    Only substituent EN is retained (core atoms have constant values).
    """

    pauling_electronegativity = {
        1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
        15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66
    }

    def calculate(self, mol, core_map):
        results = {}
        if not core_map:
            return results

        # 1. CORE ATOMS (Only Charges!)
        for name, idx in core_map['core_atoms'].items():
            atom = mol.GetAtomWithIdx(idx)
            try:
                val = float(atom.GetProp('_GasteigerCharge'))
            except:
                val = np.nan
            results[f'{name.capitalize()}_Charge'] = val

        # 2. SUBSTITUENTS (Charges + EN for first atom)
        for pos_name, subs in core_map['subs'].items():
            # R1
            if len(subs) > 0:
                self._get_sub_props(mol, subs[0], f"{pos_name}_R1", results)

            # R2 (Only for Beta)
            if pos_name == 'Beta' and len(subs) > 1:
                self._get_sub_props(mol, subs[1], f"{pos_name}_R2", results)

        # 3. KEY DIFFERENCES (Reactivity Indices)
        try:
            results['Diff_Charge_Beta_Alpha'] = results['Beta_Charge'] - results['Alpha_Charge']
            results['Diff_Charge_C_O'] = results['Carbonyl_Charge'] - results['Oxygen_Charge']
            results['Diff_Charge_Beta_Oxygen'] = results['Beta_Charge'] - results['Oxygen_Charge']
        except:
            pass

        return results

    def _get_sub_props(self, mol, atom_idx, prefix, results_dict):
        try:
            atom = mol.GetAtomWithIdx(atom_idx)
            atomic_num = atom.GetAtomicNum()

            # Charge
            try:
                charge = float(atom.GetProp('_GasteigerCharge'))
            except:
                charge = np.nan
            results_dict[f'{prefix}_Charge'] = charge

            # EN only for substituents (varies here)
            results_dict[f'{prefix}_EN'] = self.pauling_electronegativity.get(atomic_num, np.nan)

        except:
            results_dict[f'{prefix}_Charge'] = np.nan
            results_dict[f'{prefix}_EN'] = np.nan

# =============================================================================
# CHEMBERTA EMBEDDINGS (DESCRIPTORS) CALCULATOR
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
# SMART ROOTING UTILS
# =============================================================================

class SmartRooter:
    """
    Ensures SMILES are always rooted (started) at the Enone Oxygen or central C=C bond.
    Eliminates randomization in canonical SMILES generation.
    """

    def __init__(self):
        # Enone: C=C-C=O (strict pattern)
        self.enone_pattern = Chem.MolFromSmarts('C=CC=O')

        # Generic Double Bond
        self.double_bond_pattern = Chem.MolFromSmarts('C=C')

    def get_root_atom_idx(self, mol):
        """Returns the index of the best atom to start the SMILES string."""
        root_atom_idx = -1

        # PRIORITY 1: Enone Oxygen
        if mol.HasSubstructMatch(self.enone_pattern):
            matches = mol.GetSubstructMatches(self.enone_pattern)
            # In SMARTS 'C=CC=O': atoms are 0,1,2,3. Atom 3 is Oxygen.
            target_match = matches[0]
            root_atom_idx = target_match[-1]

        # PRIORITY 2: Central C=C (non-aromatic)
        elif mol.HasSubstructMatch(self.double_bond_pattern):
            matches = mol.GetSubstructMatches(self.double_bond_pattern)
            best_score = -1

            for match in matches:
                idx1, idx2 = match
                bond = mol.GetBondBetweenAtoms(idx1, idx2)

                # Skip aromatic bonds
                if bond.GetIsAromatic():
                    continue

                # Heuristic: Pick atom with more heavy neighbors (centrality)
                degree = len(mol.GetAtomWithIdx(idx1).GetNeighbors()) + \
                         len(mol.GetAtomWithIdx(idx2).GetNeighbors())

                if degree > best_score:
                    best_score = degree
                    root_atom_idx = idx1

        # FALLBACK
        if root_atom_idx == -1:
            return -1

        return root_atom_idx


# Initialize globally
smart_rooter = SmartRooter()


def get_standardized_mol(smiles):
    """Returns (smart_rooted_smiles, mol_object_with_Hs)"""
    try:
        if pd.isna(smiles):
            return None, None

        # Base Molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"Warning: Could not parse SMILES: {smiles}")
            return None, None

        # Find rooting point (Enone Oxygen)
        root_idx = smart_rooter.get_root_atom_idx(mol)

        # Generate SMILES
        if root_idx != -1:
            smart_smiles = Chem.MolToSmiles(mol, rootedAtAtom=root_idx, canonical=True, isomericSmiles=True)
        else:
            print(f" ROOTING WARNING: No Enone/Core C=C found for SMILES: {smiles}")
            print(f" -> Using default RDKit canonicalization (random start atom).")
            smart_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

        # 3D Conformer with Hs (Deterministic)
        mol_3d = Chem.MolFromSmiles(smart_smiles)
        mol_3d = Chem.AddHs(mol_3d)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        res = AllChem.EmbedMolecule(mol_3d, params)
        if res == -1:
            print(f"Warning: 3D embedding failed for {smiles}")

        AllChem.MMFFOptimizeMolecule(mol_3d)

        # Compute Gasteiger Charges
        try:
            AllChem.ComputeGasteigerCharges(mol_3d)
        except:
            print(f"Warning: Could not compute Gasteiger charges for {smiles}")

        return smart_smiles, mol_3d

    except Exception as e:
        print(f"Error processing {smiles}: {e}")
        return None, None

# =============================================================================
# PREPARE FINAL DATAFRAME WITH DESCRIPTORS
# =============================================================================

def prepare_data_from_csvs(train_csv: str, test_csv: str, target_col: str,
                           output_dir: Optional[str] = None):
    """
    Load separate train and test CSV files and calculate comprehensive descriptors.

    Parameters
    ----------
    train_csv : str
        Path to training CSV file
    test_csv : str
        Path to test CSV file
    target_col : str
        Name of target column
    output_dir : str
        Directory to save descriptor files
    config : CONFIG object
        Configuration object with descriptor settings

    Returns
    -------
    tuple: (train_data, test_data) both with calculated descriptors and target
    """

    # Config-driven descriptors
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

    print(" DESCRIPTOR PIPELINE:")
    print(f" Mordred: {mordred_features}")
    print(f" Morgan FP: {fingerprints}")
    print(f" Sterimol + Electronic: {sterimol_electronic}")
    print(f" ChemBERTa: {chembert}")
    print(f" CircuS: {include_circus}")
    print(f" ChyLine: {include_chyline}")

    # Create output directory
    output_dir = output_dir or CONFIG.get('paths.descriptors')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Add dataset column and combine
    train_df['dataset'] = 'train'
    test_df['dataset'] = 'test'
    combined_df = pd.concat([train_df, test_df], ignore_index=False)

    print(f"\nCombined dataset shape: {combined_df.shape}")

    # Calculate descriptors
    print(f"\n" + "-"*75)
    print("Calculating descriptors for COMBINED train + test dataset")
    print("-"*75)

    targets = list(combined_df[target_col])

    try:
        # Try loading pre-computed features first
        molecular_descriptors_cleaned_path = output_path / 'molecular_descriptors_all_cleaned.parquet'
        print(f"Attempting to load pre-computed features from: {molecular_descriptors_cleaned_path}")

        molecular_descriptors_cleaned = pd.read_parquet(molecular_descriptors_cleaned_path)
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

        except Exception as e:
            print(f'Error while assigning train/test cleaned data: {e}')
            raise

    except FileNotFoundError:
        # Calculate from scratch
        print("File not found. Calculating descriptors from scratch...")

        print("\n" + "-"*75)
        print("Canonicalizing SMILES & Generating 3D Conformers")
        print("-"*75)

        canonical_smiles_list = []
        mol_objs = []

        print("Processing molecules (this may take a moment)...")
        for smi in combined_df['SMILES']:
            can, mol = get_standardized_mol(smi)
            canonical_smiles_list.append(can)
            mol_objs.append(mol)

        # Mordred
        if mordred_features:
            print(" • Calculating Mordred descriptors...")
            calc = Calculator(descriptors, ignore_3D=False)
            molecular_descriptors = calc.pandas(mol_objs)
            molecular_descriptors = molecular_descriptors.applymap(
                lambda x: np.nan if isinstance(x, (mordred.error.Missing, mordred.error.Error)) else x)
            molecular_descriptors = molecular_descriptors[sorted(molecular_descriptors.columns)]
            print(f" ✓ Mordred: {molecular_descriptors.shape}")
        else:
            molecular_descriptors = pd.DataFrame()

        # Morgan fingerprints
        if fingerprints:
            print(" • Calculating Morgan fingerprints...")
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

            if molecular_descriptors.empty:
                molecular_descriptors = counts_df
            else:
                molecular_descriptors = pd.concat([molecular_descriptors, counts_df], axis=1)

            print(f" ✓ Morgan FP: {counts_df.shape}")

        # Sterimol + Electronic
        if sterimol_electronic:
            print(" • Calculating Enone Sterimol & Electronic descriptors...")

            finder = EnoneCoreFinder()
            sterimol_calc = SterimolCalculator()
            electronic_calc = ElectronicCalculator()

            descriptor_data = []
            for mol in mol_objs:
                desc = {}
                if mol:
                    core_map = finder.get_core_map(mol)
                    if core_map:
                        st_res = sterimol_calc.calculate(mol, core_map)
                        desc.update(st_res)
                        el_res = electronic_calc.calculate(mol, core_map)
                        desc.update(el_res)

                descriptor_data.append(desc)

            try:
                st_df = pd.DataFrame(descriptor_data)
                st_df.index = molecular_descriptors.index
                molecular_descriptors = pd.concat([molecular_descriptors, st_df], axis=1)
                print(f" ✓ Added {st_df.shape[1]} Enone features")
            except Exception as e:
                print(f" ✗ Sterimol + Electronic error: {e}")

        # ChemBERTa
        if chembert:
            print(" • Calculating ChemBERTa embeddings...")
            embedder = ChemBERTaEmbedder()
            if embedder.available:
                embs = [embedder.get_embedding(smi) for smi in canonical_smiles_list]
                cb_df = pd.DataFrame(embs, columns=[f'ChemBERTa_{i}' for i in range(384)])
                molecular_descriptors = pd.concat([molecular_descriptors, cb_df], axis=1)
                print(f" ✓ ChemBERTa: {cb_df.shape}")

        # CircuS and ChyLine
        if include_circus or include_chyline:
            print("Calculating CircuS/ChyLine descriptors...")
            circus_calc = CircuSDescriptorCalculator(
                use_circus=include_circus,
                use_chyline=include_chyline
            )

            features_df, metadata = circus_calc.calculate_all(
                canonical_smiles_list,
                circus_params=circus_params,
                chyline_params=chyline_params
            )

            if not features_df.empty:
                print(f"✓ Generated {metadata['total_features']} fragment features")
                print(f" - CircuS: {metadata['circus_features']}")
                print(f" - ChyLine: {metadata['chyline_features']}")

                features_df.index = range(len(combined_df))
                molecular_descriptors = pd.concat(
                    [molecular_descriptors, features_df],
                    axis=1,
                    sort=False
                )
            else:
                print("✗ No CircuS/ChyLine features generated")

        # Clean and add target
        print(f"✓ Concatenated. New shape: {molecular_descriptors.shape}")

        molecular_descriptors = molecular_descriptors.reset_index(drop=True)

        # Threshold cleaning
        nan_threshold = 0.2
        limit = len(molecular_descriptors) * nan_threshold

        cols_before = molecular_descriptors.shape[1]
        molecular_descriptors_cleaned = molecular_descriptors.dropna(axis=1, thresh=len(molecular_descriptors) - limit)
        cols_after = molecular_descriptors_cleaned.shape[1]

        print(f" • Dropped {cols_before - cols_after} columns with >{int(nan_threshold*100)}% missing values")

        # Fill remaining NaNs with median
        molecular_descriptors_cleaned['dataset'] = combined_df['dataset'].values
        train_subset = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'train']
        train_medians = train_subset.select_dtypes(include=['number']).median()
        molecular_descriptors_cleaned = molecular_descriptors_cleaned.fillna(train_medians)

        print(" • Filled remaining missing values with TRAIN set median")

        # Ensure target and dataset columns exist
        molecular_descriptors_cleaned[target_col] = targets

        # Final validation
        if molecular_descriptors_cleaned.isna().sum().sum() > 0:
            print("WARNING: NaNs still present after cleaning!")
        else:
            print("✓ Data is fully clean (no NaNs)")

        # Save files
        molecular_descriptors.to_parquet(output_path / 'molecular_descriptors_all_raw.parquet', index=True)
        molecular_descriptors_cleaned.to_parquet(output_path / 'molecular_descriptors_all_cleaned.parquet', index=True)

        train_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'train']
        test_data_cleaned = molecular_descriptors_cleaned[molecular_descriptors_cleaned['dataset'] == 'test']

        # Save separate cleaned files
        train_data_cleaned.to_parquet(output_path / 'molecular_descriptors_train_cleaned.parquet', index=True)
        test_data_cleaned.to_parquet(output_path / 'molecular_descriptors_test_cleaned.parquet', index=True)

        train_data_cleaned = train_data_cleaned.drop('dataset', axis=1, errors='ignore')
        test_data_cleaned = test_data_cleaned.drop('dataset', axis=1, errors='ignore')

    # Summary
    print(f"\n" + "="*75)
    print("DESCRIPTOR CALCULATION SUMMARY")
    print("="*75)
    print(f"Training set: {train_data_cleaned.shape[0]} samples × {train_data_cleaned.shape[1]-1} features")
    print(f"Test set: {test_data_cleaned.shape[0]} samples × {test_data_cleaned.shape[1]-1} features")
    print(f"Target column: {target_col}")
    print(f"Output directory: {output_path}")
    print("="*75)

    return train_data_cleaned, test_data_cleaned


# =============================================================================
# MACHINE LEARNING
# =============================================================================

# =============================================================================
# ADVANCED FEATURE SELECTION
# =============================================================================

class AdvancedFeatureSelector:
    """
    4-method consensus feature selection (TRAINING DATA ONLY).
    
    Two modes:
    - "fast_aggr": Aggressive single-split approach (best empirically for N=56)
      * StandardScaler
      * Permutation on single train/test split
      * Classic RFE (no CV)
      * Mutual Information
      * Strict consensus (no backfill)
    
    - "cv_safe": Conservative CV-based approach (more robust for generalization)
      * StandardScaler
      * Permutation with 5-Fold CV
      * RFECV (Recursive Feature Elimination with CV)
      * F-regression (univariate linear)
      * Consensus with optional backfill
    
    Args:
        X (pd.DataFrame): Training features
        y (pd.Series): Training target
        mode (str): "fast_aggr" or "cv_safe" (default: "fast_aggr")
    """
    
    def __init__(self, X, y, mode="fast_aggr"):
        self.X = X
        self.y = y
        self.mode = mode
        
        if mode not in ["fast_aggr", "cv_safe"]:
            raise ValueError(f"Mode must be 'fast_aggr' or 'cv_safe', got '{mode}'")
        
        self.scaler = StandardScaler() #StandardScaler() RobustScaler
        self.X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X), columns=X.columns)
        
        print(f"  AdvancedFeatureSelector initialized in MODE: {mode}")
    
    # ========================================================================
    # MODE 1: FAST_AGGR (Single Split - Aggressive)
    # ========================================================================
    
    def _permutation_importance_fast_aggr(self, n_features=15, model=None):
        """Method 1 (fast_aggr): Permutation importance - Single Split"""
        if model is None:
            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.15, random_state=42)
        
        model.fit(X_train, y_train)
        
        perm_imp = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1) #New
        
        importances = pd.Series(perm_imp.importances_mean, index=self.X.columns)
        return importances.nlargest(n_features).index.tolist()
    
    def _rfe_selection_fast_aggr(self, n_features=15):
        """Method 2 (fast_aggr): Standard RFE (no CV)"""
        os.environ['PYTHONWARNINGS'] = 'ignore'
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rfe = RFE(model, n_features_to_select=n_features, step=1)
            rfe.fit(self.X_scaled, self.y)
        
        return list(self.X.columns[rfe.support_])
    
    def _mutual_information_fast_aggr(self, n_features=15):
        """Method 3 (fast_aggr): Mutual Information"""
        mi_scores = mutual_info_regression(self.X_scaled, self.y, random_state=42) #n_neighbors=5
        mi_series = pd.Series(mi_scores, index=self.X.columns)
        return mi_series.nlargest(n_features).index.tolist()
    
    # ========================================================================
    # MODE 2: CV_SAFE (5-Fold CV - Conservative)
    # ========================================================================
    
    def _permutation_importance_cv_safe(self, n_features=15, model=None):
        """Method 1 (cv_safe): Permutation importance with 5-Fold CV"""
        if model is None:
            model = GradientBoostingRegressor(n_estimators=50, max_depth=3, subsample=0.8, 
                                             min_samples_leaf=5, random_state=42)
        
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        fold_importances = []
        
        for train_idx, val_idx in kf.split(self.X_scaled, self.y):
            X_train_fold = self.X_scaled.iloc[train_idx]
            y_train_fold = self.y.iloc[train_idx]
            X_val_fold = self.X_scaled.iloc[val_idx]
            y_val_fold = self.y.iloc[val_idx]
            
            model_fold = clone(model)
            model_fold.fit(X_train_fold, y_train_fold)
            
            perm_imp = permutation_importance(
                model_fold, X_val_fold, y_val_fold,
                n_repeats=5,
                random_state=42,
                n_jobs=-1
            )
            
            fold_importances.append(perm_imp.importances_mean)
        
        avg_importances = np.mean(fold_importances, axis=0)
        importances_series = pd.Series(avg_importances, index=self.X.columns)
        
        return importances_series.nlargest(n_features).index.tolist()
    
    def _rfe_selection_cv_safe(self, n_features=15):
        """Method 2 (cv_safe): RFECV (Recursive Feature Elimination with CV)"""
        os.environ['PYTHONWARNINGS'] = 'ignore'
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=3,
                                         max_features=1.0, random_state=42, n_jobs=1) #n_jobs=-1
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            rfecv = RFECV(
                estimator=model,
                step=1,
                cv=cv,
                scoring='neg_root_mean_squared_error',
                min_features_to_select=1,
                n_jobs=-1
            )
            rfecv.fit(self.X_scaled, self.y)
        
        feature_ranks = pd.DataFrame({'feature': self.X.columns, 'rank': rfecv.ranking_})
        feature_ranks = feature_ranks.sort_values('rank')
        best_features = feature_ranks.head(n_features)['feature'].tolist()
        
        return best_features
    
    def _mutual_information_cv_safe(self, n_features=15):
        """Method 3 (cv_safe): F-regression (Univariate Linear)"""
        f_scores, _ = f_regression(self.X_scaled, self.y)
        f_scores = np.nan_to_num(f_scores)
        scores_series = pd.Series(f_scores, index=self.X.columns)
        
        return scores_series.nlargest(n_features).index.tolist()
    
    # ========================================================================
    # UNIFIED PUBLIC INTERFACE (Dispatch to Mode)
    # ========================================================================
    
    def permutation_importance_selection(self, n_features=15, model=None):
        """Permutation importance (dispatches to mode)"""
        if self.mode == "fast_aggr":
            return self._permutation_importance_fast_aggr(n_features, model)
        else:  # cv_safe
            return self._permutation_importance_cv_safe(n_features, model)
    
    def rfe_selection(self, n_features=15):
        """RFE / RFECV (dispatches to mode)"""
        if self.mode == "fast_aggr":
            return self._rfe_selection_fast_aggr(n_features)
        else:  # cv_safe
            return self._rfe_selection_cv_safe(n_features)
    
    def mutual_information_selection(self, n_features=15):
        """Mutual Information / F-regression (dispatches to mode)"""
        if self.mode == "fast_aggr":
            return self._mutual_information_fast_aggr(n_features)
        else:  # cv_safe
            return self._mutual_information_cv_safe(n_features)
    
    def consensus_selection(self, n_features=15, min_methods=2, search_multiplier=1.5,
                           backfill=None):
        """
        Method 4: Consensus voting.
        
        Args:
            n_features (int): Target number of features to return.
            min_methods (int): Minimum methods that must agree (votes).
            search_multiplier (float): Pool expansion factor for sub-methods.
            backfill (bool): Whether to fill missing features (if None, mode decides)
                - fast_aggr defaults to False (strict consensus)
                - cv_safe defaults to False (but can override to True)
        """
        
        if backfill is None:
            backfill = (self.mode == "cv_safe")
        
        n_search = int(max(n_features * search_multiplier, n_features + 2))
        n_search = min(n_search, self.X.shape[1])
        
        print(f" Running consensus selection ({self.mode} mode)...")
        print(f"  Target: {n_features} | Pool: {n_search} | backfill={backfill}")
        
        perm_feats = self.permutation_importance_selection(n_features=n_search)
        rfe_feats = self.rfe_selection(n_features=n_search)
        mi_feats = self.mutual_information_selection(n_features=n_search)
        
        all_feats = perm_feats + rfe_feats + mi_feats
        feat_counts = Counter(all_feats)
        
        candidates = [f for f, count in feat_counts.items() if count >= min_methods]
        print(f"  Found {len(candidates)} candidates with >= {min_methods} votes.")
        
        if backfill and len(candidates) < n_features:
            missing = n_features - len(candidates)
            print(f"  Backfilling {missing} features from RFE (Priority).")
            
            fillers = [f for f in rfe_feats if f not in candidates]
            
            if len(fillers) < missing:
                remaining = missing - len(fillers)
                fillers_perm = [f for f in perm_feats if f not in candidates and f not in fillers]
                fillers.extend(fillers_perm[:remaining])
            
            candidates.extend(fillers[:missing])
        
        if len(candidates) > n_features:
            def sort_key(feat):
                return (feat_counts[feat],
                        1 if feat in rfe_feats else 0,
                        1 if feat in perm_feats else 0)
            
            candidates.sort(key=sort_key, reverse=True)
            candidates = candidates[:n_features]
        
        print(f"  Final consensus: {len(candidates)} features")
        
        return candidates
    

def select_features_advanced(data, target_col, method='consensus', n_features=20, 
                            mode='fast_aggr', **kwargs):
    """
    Advanced feature selection wrapper.
    
    Parameters
    ----------
    data : pd.DataFrame
        Dataset with features and target
    target_col : str
        Name of target column
    method : str
        Selection method: 'consensus', 'permutation', 'rfe', 'mutual_info'
    n_features : int
        Number of features to select
    mode : str
        'fast_aggr' (single-split, aggressive) or 'cv_safe' (5-fold CV, conservative)
    **kwargs
        Additional parameters (search_multiplier, backfill, etc.)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with selected feature names
    """
    
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    X = X.fillna(X.median())
    
    selector = AdvancedFeatureSelector(X, y, mode=mode)
    
    if method == 'consensus':
        selected = selector.consensus_selection(n_features=n_features, **kwargs)
    elif method == 'permutation':
        selected = selector.permutation_importance_selection(n_features=n_features)
    elif method == 'rfe':
        selected = selector.rfe_selection(n_features=n_features)
    elif method == 'mutual_info':
        selected = selector.mutual_information_selection(n_features=n_features)
    else:
        selected = selector.consensus_selection(n_features=n_features, **kwargs)
    
    return pd.DataFrame({'feature': selected})

    
# =============================================================================
# BASELINE MODELS
# =============================================================================

class BaselineModels:
    """Statistical validation baselines.
    
    - baselinedummymean(): Absolute performance floor
    - baselinetargetshuffling(): Null hypothesis (100 permutations) → strong randomization test
    """
    
    @staticmethod
    def baseline_dummy_mean(y_train, y_test):
        """Dummy: predict mean"""
        mean_pred = np.full_like(y_test, np.mean(y_train), dtype=float)
        rmse = math.sqrt(mean_squared_error(y_test, mean_pred))
        r2 = r2_score(y_test, mean_pred)
        return rmse, r2
    
    @staticmethod
    def baseline_target_shuffling(X_train, X_test, y_train, y_test, n_shuffles=100):
        """Target shuffling: strongest validation test"""
        null_rmse_list = []
        
        os.environ['PYTHONWARNINGS'] = 'ignore'

        for shuffle_iter in range(n_shuffles):
            y_shuffled = np.random.permutation(y_train)
            model = RandomForestRegressor(n_estimators=100, random_state=42 + shuffle_iter, n_jobs=-1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_shuffled)
            y_pred = model.predict(X_test)
            rmse = math.sqrt(mean_squared_error(y_test, y_pred))
            null_rmse_list.append(rmse)
        
        return np.mean(null_rmse_list), np.std(null_rmse_list), null_rmse_list


# =============================================================================
# HYPERPARAMETER OPTIMIZATION
# =============================================================================

class HyperparameterOptimizer:
    """GridSearchCV optimization for 7 ML algorithms using PIPELINES.
    
    Comprehensive parameter grids with nested 5-fold CV (scoring='neg_root_mean_squared_error' or 'r2).
    Returns best_params, best_score, and total combinations tested.
    
    Static methods for each algorithm with wide grids.

    Ensures scaling happens inside CV folds (preventing data leakage).
    """
    @staticmethod
    def _optimize_pipeline(X_train, y_train, estimator, param_grid_raw, cv=5):
        """Helper to run GridSearchCV on a Pipeline(Imputer->Scaler->Model)"""
        
        # 1. Build Pipeline
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()), #StandardScaler RobustScaler
            ('model', estimator)
        ])
        
        # 2. Rename params to model__param
        param_grid = {f"model__{k}": v for k, v in param_grid_raw.items()}
        
        # 3. GridSearch
        gs = GridSearchCV(
            pipeline, 
            param_grid, 
            cv = KFold(n_splits=cv, shuffle=True, random_state=42), 
            scoring='neg_root_mean_squared_error',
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
            RandomForestRegressor(random_state=42), #del n_jobs=-1
            HyperparametersConfig.RANDOM_FOREST, cv=cv
        )
        
    @staticmethod
    def optimize_xgboost(X_train, y_train, cv=5):
        """GridSearchCV optimization for XGBoost"""

        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            xgb.XGBRegressor(random_state=42),
            HyperparametersConfig.XGBOOST, cv=cv
        )
        
    
    @staticmethod
    def optimize_gradient_boosting(X_train, y_train, cv=5):
        """GridSearchCV optimization for Gradient Boosting"""
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            GradientBoostingRegressor(random_state=42),
            HyperparametersConfig.GRADIENT_BOOSTING, cv=cv
        )

    @staticmethod
    def optimize_ridge_regression(X_train, y_train, cv=5):
        """GridSearchCV optimization for Ridge"""
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            Ridge(),
            HyperparametersConfig.RIDGE_REGRESSION, cv=cv
        )

    @staticmethod
    def optimize_decision_tree(X_train, y_train, cv=5):
        """GridSearchCV optimization for Decision Tree"""
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            DecisionTreeRegressor(random_state=42),
            HyperparametersConfig.DECISION_TREE, cv=cv
        )

    @staticmethod
    def optimize_knn(X_train, y_train, cv=5):
        """GridSearchCV optimization for KNN"""
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            KNeighborsRegressor(),
            HyperparametersConfig.KNN, cv=cv
        )

    @staticmethod
    def optimize_svr(X_train, y_train, cv=5):
        """GridSearchCV optimization for SVR"""
        return HyperparameterOptimizer._optimize_pipeline(
            X_train, y_train, 
            SVR(),
            HyperparametersConfig.SVM, cv=cv
        )
    
# =============================================================================
# PREPARE FINAL MODEL
# =============================================================================

def prepare_model(X_train, X_test, y_train, y_test,
                 cv_folds=5, prefit_model=None, method_name='unknown'):
    """ Train model with hyperparameter optimization
        Train/Evaluate model. 
        If prefit_model (Pipeline) is provided, use it directly (skip retraining)."""

    if prefit_model is not None:
        best_model = prefit_model
        # It's already fitted on X_train during GridSearchCV(refit=True)

    # Predictions
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)

    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = math.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = math.sqrt(mean_squared_error(y_test, y_pred_test))

    # Rigorous Validation (CV, Bootstrap, AOA)
    validator = RigorousValidator(X_train, X_test, y_train, y_test, best_model, method_name)
    cv_results = validator.cross_validation_analysis(n_folds=cv_folds)
    bootstrap_results = validator.bootstrap_confidence_intervals(n_bootstrap=100)
    aoa_results = validator.area_of_applicability()

    return {
        'model': best_model,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'cv_r2_mean': cv_results['cv_r2_mean'],
        'cv_r2_std': cv_results['cv_r2_std'],
        'cv_rmse_mean': cv_results['cv_rmse_mean'],
        'cv_rmse_std': cv_results['cv_rmse_std'],
        'bootstrap': bootstrap_results,
        'aoa': aoa_results,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
    }

# =============================================================================
# RIGOROUS VALIDATION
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
    
    
    def __init__(self, X_train, X_test, y_train, y_test, model, method_name='unknown'):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model = model
        self.method_name = method_name
    
    def cross_validation_analysis(self, n_folds=5):
        """5-fold CV with uncertainty quantification"""
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_scores = []
        fold_rmse = []
        
        for train_idx, val_idx in kf.split(self.X_train):
            X_fold_train = self.X_train.iloc[train_idx]
            X_fold_val = self.X_train.iloc[val_idx]
            y_fold_train = self.y_train.iloc[train_idx]
            y_fold_val = self.y_train.iloc[val_idx]
            
            fold_model = clone(self.model)
            fold_model.fit(X_fold_train, y_fold_train)
            
            y_pred = fold_model.predict(X_fold_val)
            fold_r2 = r2_score(y_fold_val, y_pred)
            fold_rmse_score = math.sqrt(mean_squared_error(y_fold_val, y_pred))
            
            cv_scores.append(fold_r2)
            fold_rmse.append(fold_rmse_score)
        
        return {
            'cv_r2': np.array(cv_scores),
            'cv_r2_mean': np.mean(cv_scores),
            'cv_r2_std': np.std(cv_scores),
            'cv_rmse_mean': np.mean(fold_rmse),
            'cv_rmse_std': np.std(fold_rmse),
        }
    
    def bootstrap_confidence_intervals(self, n_bootstrap=100):
        """Bootstrap aggregation for uncertainty quantification"""
        bootstrap_preds = []
        
        for boot in range(n_bootstrap):
            indices = np.random.choice(len(self.X_train), 
                                     size=len(self.X_train), replace=True)
            X_boot = self.X_train.iloc[indices]
            y_boot = self.y_train.iloc[indices]
            
            boot_model = clone(self.model)
            boot_model.fit(X_boot, y_boot)
            
            y_pred_boot = boot_model.predict(self.X_test)
            bootstrap_preds.append(y_pred_boot)
        
        bootstrap_preds = np.array(bootstrap_preds)
        
        return {
            'lower_95': np.percentile(bootstrap_preds, 2.5, axis=0),
            'median': np.percentile(bootstrap_preds, 50, axis=0),
            'upper_95': np.percentile(bootstrap_preds, 97.5, axis=0),
            'std_dev': np.std(bootstrap_preds, axis=0),
        }
    
    def area_of_applicability(self):
        """Convex hull analysis for applicability domain"""
        
        scaler = StandardScaler()  #StandardScaler() RobustScaler
        X_train_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test) 

        number_of_features = self.X_train.shape[1]

        method = self.method_name
        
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
        plt.savefig('applicability_domain_highres_'+str(method)+'_'+str(number_of_features)+'_.pdf', dpi=300, bbox_inches='tight',
            format='pdf', facecolor='white')
        print("✓ High-res PDF saved as 'applicability_domain_highres_'"+str(method)+'_'+str(number_of_features)+"'_.pdf'")
        
        return {
            'inside_mask': inside_mask,
            'n_interpolative': np.sum(inside_mask),
            'n_extrapolative': np.sum(~inside_mask),
            'pct_interpolative': 100 * np.sum(inside_mask) / len(inside_mask),
            'pct_extrapolative': 100 * np.sum(~inside_mask) / len(inside_mask),
        }
    
    @staticmethod
    def statistical_test(our_rmse, null_rmse_dist):
        """t-test: our model vs null hypothesis"""
        null_mean = np.mean(null_rmse_dist)
        null_std = np.std(null_rmse_dist)
        n_null = len(null_rmse_dist)
        
        # Two-tailed t-test (model ≠ null)
        t_stat = (null_mean - our_rmse) / (null_std / np.sqrt(n_null))
        p_value = 2 * stats.t.cdf(-abs(t_stat), n_null - 1)  # Two-tailed
        
        # CRITICAL: Model must be BETTER than null (lower RMSE)
        better_than_null = our_rmse < null_mean
        significantly_better = our_rmse < (null_mean - 2 * null_std)
        
        # SENSIBLE SIGNIFICANCE: low p-value AND better performance
        significant = better_than_null and (p_value < 0.05)
        truly_significant = significantly_better and (p_value < 0.01)
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'better_than_null': better_than_null,
            'significantly_better': significantly_better,
            'significant': significant,
            'truly_significant': truly_significant,
            'null_rmse_mean': null_mean,
            'null_rmse_std': null_std,
            'threshold_good': null_mean - 2 * null_std,
            'our_rmse': our_rmse
        }



# =============================================================================
# HELPERS
# =============================================================================

# =============================================================================
# FEATURE CORRELATION ANALYSIS
# =============================================================================

def print_feature_correlations(data, selected_features, target_col):
    """
    Print selected features with their correlation to target variable
    USING TRAINING DATASET (same as feature selection)
    """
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
    print(f" FEATURE CORRELATIONS WITH TARGET {target_col} ".center(73))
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
# FEATURE PRE-FILTERING UTILITIES
# =============================================================================

def drop_high_nan_features(X: pd.DataFrame, target_col: str = 'ee', 
                          max_nan_ratio: float = 0.2) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove features with excessive missing values (> max_nan_ratio).

    Parameters
    ----------
    X : pd.DataFrame
        Input features + optional target column
    target_col : str, optional
        Target column name to preserve (not removed)
    max_nan_ratio : float
        Maximum NaN ratio (0.0-1.0) to retain feature

    Returns
    -------
    tuple: (filtered_df, kept_columns)
        Cleaned data + list of retained column names

    Notes
    -----
    - Protects target column from removal
    - Handles edge cases gracefully
    - Prints summary statistics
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
    print(f" Start features: {features.shape[1]}")
    print(f" Kept features: {len(kept_cols)}")
    print(f" Removed: {features.shape[1] - len(kept_cols)}")

    X_reduced = features[kept_cols]

    if target is not None:
        X_reduced = pd.concat([X_reduced, target], axis=1)

    return X_reduced, kept_cols


def remove_low_variance_features(X: pd.DataFrame, target_col: str = 'ee',
                                 threshold: float = 0.01) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove near-constant features using VarianceThreshold.

    Parameters
    ----------
    X : pd.DataFrame
        Input features + optional target column
    target_col : str, optional
        Target column name to preserve
    threshold : float
        Minimum variance threshold to retain features

    Returns
    -------
    tuple: (filtered_df, kept_columns)
        Variance-filtered data + list of retained column names

    Notes
    -----
    - Uses sklearn VarianceThreshold on numeric columns only
    - Target column is protected from removal
    - Non-numeric columns are also protected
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


def drop_highly_correlated_features(train_data: pd.DataFrame, target_col: str = 'ee',
                                    threshold: float = 0.95) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove highly collinear feature pairs (|correlation| > threshold).

    For each pair of correlated features, removes the one with 
    LOWER correlation to the target variable.

    Parameters
    ----------
    train_data : pd.DataFrame
        Training data (TRAINING ONLY - prevents data leakage)
    target_col : str
        Target column name (used to determine which feature to keep)
    threshold : float
        Maximum absolute correlation (0.0-1.0) to retain both features

    Returns
    -------
    tuple: (reduced_df, kept_columns)
        Collinearity-filtered data + list of retained column names
    """

    threshold = threshold or CONFIG.get('filters.correlation_threshold', 0.95)
    
    # 1. Separate features and target
    features = train_data.drop(columns=[target_col]).select_dtypes(include=['number'])
    target = train_data[target_col]

    # EDGE CASE #1: Less than 2 features
    if features.shape[1] < 2:
        print(f"  Only {features.shape[1]} feature(s), skipping collinearity check")
        return pd.concat([features, target], axis=1), features.columns.tolist()

    # EDGE CASE #2: NaN in features (fill with 0 for calculation)
    if features.isna().any().any():
        features = features.fillna(0)

    # 2. Calculate Feature-Feature Correlation Matrix
    corr_matrix = features.corr().abs()

    # 3. Calculate Feature-Target Correlation Vector (NEW LOGIC)
    # Calculates abs correlation of each feature with the target
    target_corrs = features.corrwith(target).abs().fillna(0)

    # 4. Upper triangle (avoid double-counting)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # 5. Select feature with LOWER target correlation for removal
    to_drop = set()

    for col in upper.columns:
        for row in upper.index:
            if upper.loc[row, col] > threshold:

                if target_corrs[row] < target_corrs[col]:
                    to_drop.add(row)  # Drop row because it predicts target worse
                else:
                    to_drop.add(col)  # Drop col because it predicts target worse

    to_drop = list(to_drop)
    kept = [c for c in features.columns if c not in to_drop]

    print(f"\n[Collinearity Filter]")
    print(f" Strategy: Keep feature with higher correlation to '{target_col}'")
    print(f" Start features: {features.shape[1]}")
    print(f" Kept features: {len(kept)}")
    print(f" Removed: {len(to_drop)}")

    reduced = pd.concat([features[kept], target], axis=1)

    return reduced, kept