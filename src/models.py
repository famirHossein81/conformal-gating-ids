"""
src/models.py - Model Implementations, Cascades, and Pipelines
Implements Step 6 of the pre-registered pipeline.
Supports Flat Learners (LightGBM, XGBoost, Random Forest, MLP),
Imbalance Baselines (SMOTE-NC + LightGBM, BalancedRandomForest),
and Cascades (2-tier, 3-tier) with exact routing tracing.
"""

import time
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE, SMOTENC

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import class_weight_map, sample_weights


# ==============================================================================
# CATEGORICAL & NUMERIC ENCODING
# ==============================================================================

class TabularPreprocessor:
    """
    Fits categorical frequency encoding (trees) or one-hot (MLP)
    and median imputation strictly on the training partition.
    """
    def __init__(self, categorical_cols: List[str], numeric_cols: List[str], for_mlp: bool = False, seed: int = 2026):
        self.categorical_cols = list(categorical_cols)
        self.numeric_cols = list(numeric_cols)
        self.for_mlp = for_mlp
        self.seed = seed
        self.cat_freq_maps: Dict[str, Dict[Any, int]] = {}
        self.imputer = SimpleImputer(strategy="median")
        self.quantile_transformer = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=1000,
            subsample=200_000,
            random_state=seed,
        )
        self.mlp_top30_levels: Dict[str, List[Any]] = {}

    def fit(self, X: pd.DataFrame):
        X = X.copy()
        # 1. Fit tree frequency maps or MLP top 30
        for col in self.categorical_cols:
            series = X[col].astype(str).str.strip()
            counts = series.value_counts()
            levels_ordered = list(counts.index)
            self.cat_freq_maps[col] = {lvl: idx for idx, lvl in enumerate(levels_ordered)}
            if self.for_mlp:
                self.mlp_top30_levels[col] = levels_ordered[:30]

        # 2. Fit numeric imputer
        if self.numeric_cols:
            num_data = X[self.numeric_cols].to_numpy(dtype=np.float32)
            self.imputer.fit(num_data)
            if self.for_mlp:
                imputed = self.imputer.transform(num_data)
                self.quantile_transformer.fit(imputed)
        return self

    def transform_tree(self, X: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Integer codes ordered by frequency, unseen -> n_levels."""
        X = X.copy()
        arrays = []
        feature_names = []

        # Numerics
        if self.numeric_cols:
            num_arr = X[self.numeric_cols].to_numpy(dtype=np.float32)
            arrays.append(num_arr)
            feature_names.extend(self.numeric_cols)

        # Categoricals
        for col in self.categorical_cols:
            mapping = self.cat_freq_maps[col]
            n_levels = len(mapping)
            series = X[col].astype(str).str.strip()
            codes = series.map(mapping).fillna(n_levels).to_numpy(dtype=np.float32)
            arrays.append(codes[:, None])
            feature_names.append(col)

        if arrays:
            X_out = np.hstack(arrays).astype(np.float32)
        else:
            X_out = np.empty((len(X), 0), dtype=np.float32)
        return X_out, feature_names

    def transform_imputed_tree(self, X: pd.DataFrame) -> np.ndarray:
        """For RF/BRF: numerics imputed with training median, categoricals integer encoded."""
        X = X.copy()
        arrays = []
        if self.numeric_cols:
            num_arr = X[self.numeric_cols].to_numpy(dtype=np.float32)
            num_imputed = self.imputer.transform(num_arr)
            arrays.append(num_imputed)

        for col in self.categorical_cols:
            mapping = self.cat_freq_maps[col]
            n_levels = len(mapping)
            series = X[col].astype(str).str.strip()
            codes = series.map(mapping).fillna(n_levels).to_numpy(dtype=np.float32)
            arrays.append(codes[:, None])

        return np.hstack(arrays).astype(np.float32)

    def transform_mlp(self, X: pd.DataFrame) -> np.ndarray:
        """For MLP: quantile-transformed numerics + top-30 one-hot + other column."""
        X = X.copy()
        arrays = []
        if self.numeric_cols:
            num_arr = X[self.numeric_cols].to_numpy(dtype=np.float32)
            imputed = self.imputer.transform(num_arr)
            norm_num = self.quantile_transformer.transform(imputed).astype(np.float32)
            arrays.append(norm_num)

        for col in self.categorical_cols:
            top_levels = self.mlp_top30_levels[col]
            series = X[col].astype(str).str.strip()
            for lvl in top_levels:
                arrays.append((series == lvl).to_numpy(dtype=np.float32)[:, None])
            # "other" column
            arrays.append((~series.isin(top_levels)).to_numpy(dtype=np.float32)[:, None])

        return np.hstack(arrays).astype(np.float32)


# ==============================================================================
# MLP PYTORCH MODEL
# ==============================================================================

class PyTorchMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    class_weights: Dict[Any, float],
    classes: List[str],
    lr: float = 1e-3,
    dropout: float = 0.1,
    batch_size: int = 2048,
    max_epochs: int = 50,
    patience: int = 5,
    seed: int = 2026,
    device: Optional[str] = None,
) -> Tuple[PyTorchMLP, float]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int64)

    # 10% group-stratified validation split OF THE TRAINING PART
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    tr_sub, val_sub = next(sgkf.split(X_train, y_idx, groups_train))

    X_tr_t = torch.tensor(X_train[tr_sub], dtype=torch.float32)
    y_tr_t = torch.tensor(y_idx[tr_sub], dtype=torch.long)
    X_val_t = torch.tensor(X_train[val_sub], dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_idx[val_sub], dtype=torch.long).to(device)

    # Weights tensor in class order
    w_vec = torch.tensor([class_weights[c] for c in classes], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=w_vec)

    train_ds = TensorDataset(X_tr_t, y_tr_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = PyTorchMLP(X_train.shape[1], len(classes), dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_weights = None
    no_improve = 0

    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()

        # Validation loss
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = float(criterion(val_out, y_val_t).item())

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    fit_sec = time.time() - t0
    return model, fit_sec


# ==============================================================================
# MODEL BUILDERS
# ==============================================================================

def train_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    sample_w: np.ndarray,
    cat_indices: List[int],
    params: Dict[str, Any],
    seed: int = 10000,
) -> Tuple[lgb.LGBMClassifier, float]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int32)

    lgb_params = {
        "n_estimators": params.get("n_estimators", 150),
        "num_leaves": params.get("num_leaves", 63),
        "max_depth": params.get("max_depth", -1),
        "learning_rate": params.get("learning_rate", 0.05),
        "min_child_samples": params.get("min_child_samples", 20),
        "subsample": params.get("bagging_fraction", 0.8),
        "subsample_freq": 1 if params.get("bagging_fraction", 1.0) < 1.0 else 0,
        "colsample_bytree": params.get("feature_fraction", 0.8),
        "reg_lambda": params.get("lambda_l2", 1.0),
        "max_delta_step": params.get("max_delta_step", 0.0),
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 4,
        "verbose": -1,
    }

    model = lgb.LGBMClassifier(**lgb_params)
    t0 = time.time()
    model.fit(
        X_train,
        y_idx,
        sample_weight=sample_w,
        categorical_feature=cat_indices if cat_indices else "auto",
    )
    fit_sec = time.time() - t0
    return model, fit_sec


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    sample_w: np.ndarray,
    params: Dict[str, Any],
    seed: int = 10000,
) -> Tuple[xgb.XGBClassifier, float]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int32)

    xgb_params = {
        "n_estimators": params.get("n_estimators", 150),
        "max_depth": params.get("max_depth", 6),
        "learning_rate": params.get("learning_rate", 0.05),
        "min_child_weight": params.get("min_child_weight", 1),
        "subsample": params.get("subsample", 0.8),
        "colsample_bytree": params.get("colsample_bytree", 0.8),
        "reg_lambda": params.get("reg_lambda", 1.0),
        "random_state": seed,
        "n_jobs": 4,
        "tree_method": "hist",
        "eval_metric": "mlogloss" if len(classes) > 2 else "logloss",
    }

    model = xgb.XGBClassifier(**xgb_params)
    t0 = time.time()
    model.fit(X_train, y_idx, sample_weight=sample_w)
    fit_sec = time.time() - t0
    return model, fit_sec


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    sample_w: np.ndarray,
    params: Dict[str, Any],
    seed: int = 10000,
) -> Tuple[RandomForestClassifier, float]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int32)

    rf_params = {
        "n_estimators": params.get("n_estimators", 300),
        "max_depth": params.get("max_depth", None),
        "min_samples_leaf": params.get("min_samples_leaf", 1),
        "max_features": params.get("max_features", "sqrt"),
        "max_samples": 0.5,
        "random_state": seed,
        "n_jobs": 4,
    }

    model = RandomForestClassifier(**rf_params)
    t0 = time.time()
    model.fit(X_train, y_idx, sample_weight=sample_w)
    fit_sec = time.time() - t0
    return model, fit_sec


def train_balanced_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    params: Dict[str, Any],
    seed: int = 10000,
) -> Tuple[BalancedRandomForestClassifier, float]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int32)

    brf_params = {
        "n_estimators": params.get("n_estimators", 300),
        "max_depth": params.get("max_depth", None),
        "min_samples_leaf": params.get("min_samples_leaf", 1),
        "max_features": params.get("max_features", "sqrt"),
        "max_samples": 0.5,
        "random_state": seed,
        "n_jobs": 4,
    }

    model = BalancedRandomForestClassifier(**brf_params)
    t0 = time.time()
    model.fit(X_train, y_idx)
    fit_sec = time.time() - t0
    return model, fit_sec


def train_smote_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    rare_classes: List[str],
    cat_indices: List[int],
    params: Dict[str, Any],
    seed: int = 10000,
) -> Tuple[lgb.LGBMClassifier, float]:
    """
    SMOTE-LGBM:
    Oversamples only rare classes up to 2% of training size.
    Trains flat LightGBM with unweighted loss ('none').
    """
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_train], dtype=np.int32)

    counts = pd.Series(y_train).value_counts().to_dict()
    n_train = len(y_train)
    target_count = round(0.02 * n_train)

    sampling_strategy = {}
    for r in rare_classes:
        if r in counts:
            cur = counts[r]
            if cur >= 2 and cur < target_count:
                sampling_strategy[class_to_idx[r]] = target_count

    n_min = min(counts.values()) if counts else 1
    k_neighbors = max(1, min(5, n_min - 1))

    t0 = time.time()
    if sampling_strategy:
        if cat_indices:
            smote = SMOTENC(
                categorical_features=cat_indices,
                sampling_strategy=sampling_strategy,
                k_neighbors=k_neighbors,
                random_state=seed,
            )
        else:
            smote = SMOTE(
                sampling_strategy=sampling_strategy,
                k_neighbors=k_neighbors,
                random_state=seed,
            )
        X_res, y_res = smote.fit_resample(X_train, y_idx)
    else:
        X_res, y_res = X_train, y_idx

    lgb_params = {
        "n_estimators": params.get("n_estimators", 150),
        "num_leaves": params.get("num_leaves", 63),
        "max_depth": params.get("max_depth", -1),
        "learning_rate": params.get("learning_rate", 0.05),
        "min_child_samples": params.get("min_child_samples", 20),
        "subsample": params.get("bagging_fraction", 0.8),
        "subsample_freq": 1 if params.get("bagging_fraction", 1.0) < 1.0 else 0,
        "colsample_bytree": params.get("feature_fraction", 0.8),
        "reg_lambda": params.get("lambda_l2", 1.0),
        "max_delta_step": params.get("max_delta_step", 0.0),
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 4,
        "verbose": -1,
    }

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_res,
        y_res,
        categorical_feature=cat_indices if cat_indices else "auto",
    )
    fit_sec = time.time() - t0
    return model, fit_sec


# ==============================================================================
# CASCADES (2-Tier & 3-Tier)
# ==============================================================================

class TwoTierCascade:
    """
    2-Tier Cascade:
      Level 0: Binary Benign vs Attack.
      Level 1: Multiclass over Attack Classes only.
    """
    def __init__(self, lgbm_params: Dict[str, Any], cat_indices: List[int], seed: int = 10000):
        self.params = dict(lgbm_params)
        self.cat_indices = list(cat_indices)
        self.seed = seed
        self.l0_model: Optional[lgb.LGBMClassifier] = None
        self.l1_model: Optional[lgb.LGBMClassifier] = None
        self.attack_classes: List[str] = []
        self.fit_seconds: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        weight_scheme: str,
        beta: Optional[float] = None,
        s: float = 1.0,
        preserve_l0_subclass_weights: bool = False,
    ):
        t0 = time.time()
        # 1. Level 0: Binary
        is_attack = (y_train != "Benign").astype(np.int32)
        if preserve_l0_subclass_weights:
            w_map_0 = class_weight_map(y_train, scheme=weight_scheme, beta=beta, s=s)
            sw_0 = sample_weights(y_train, w_map_0)
        else:
            y_binary = np.where(is_attack == 1, "Attack", "Benign")
            w_map_0 = class_weight_map(y_binary, scheme=weight_scheme, beta=beta, s=s)
            sw_0 = sample_weights(y_binary, w_map_0)

        self.l0_model = lgb.LGBMClassifier(
            **self._build_params(self.seed)
        )
        self.l0_model.fit(
            X_train,
            is_attack,
            sample_weight=sw_0,
            categorical_feature=self.cat_indices if self.cat_indices else "auto",
        )

        # 2. Level 1: Multiclass on Attacks Only
        attack_mask = is_attack == 1
        X_att = X_train[attack_mask]
        y_att = y_train[attack_mask]

        self.attack_classes = sorted(list(np.unique(y_att)))
        att_to_idx = {c: i for i, c in enumerate(self.attack_classes)}
        y_att_idx = np.array([att_to_idx[c] for c in y_att], dtype=np.int32)

        w_map_1 = class_weight_map(y_att, scheme=weight_scheme, beta=beta, s=s)
        sw_1 = sample_weights(y_att, w_map_1)

        self.l1_model = lgb.LGBMClassifier(
            **self._build_params(self.seed + 1)
        )
        self.l1_model.fit(
            X_att,
            y_att_idx,
            sample_weight=sw_1,
            categorical_feature=self.cat_indices if self.cat_indices else "auto",
        )
        self.fit_seconds = time.time() - t0
        return self

    def predict_l0_benign_prob(self, X: np.ndarray) -> np.ndarray:
        """Return P(Benign) from Level 0."""
        # Class 0 is Benign (since is_attack == 0 is Benign)
        proba = self.l0_model.predict_proba(X)
        return proba[:, 0]

    def predict_l1_attack_proba(self, X: np.ndarray) -> np.ndarray:
        """Return attack multiclass posterior distribution."""
        return self.l1_model.predict_proba(X)

    def _build_params(self, seed: int) -> Dict[str, Any]:
        return {
            "n_estimators": self.params.get("n_estimators", 150),
            "num_leaves": self.params.get("num_leaves", 63),
            "max_depth": self.params.get("max_depth", -1),
            "learning_rate": self.params.get("learning_rate", 0.05),
            "min_child_samples": self.params.get("min_child_samples", 20),
            "subsample": self.params.get("bagging_fraction", 0.8),
            "subsample_freq": 1 if self.params.get("bagging_fraction", 1.0) < 1.0 else 0,
            "colsample_bytree": self.params.get("feature_fraction", 0.8),
            "reg_lambda": self.params.get("lambda_l2", 1.0),
            "max_delta_step": self.params.get("max_delta_step", 0.0),
            "random_state": seed,
            "deterministic": True,
            "force_col_wise": True,
            "n_jobs": 4,
            "verbose": -1,
        }


class ThreeTierCascade:
    """
    3-Tier Cascade:
      Level 0: Binary Benign vs Attack.
      Level 1: Attack Family Classifier on Attack Rows.
      Level 2: Intra-family classifiers for families with >= 2 classes.
    """
    def __init__(
        self,
        family_map: Dict[str, str],
        lgbm_params: Dict[str, Any],
        cat_indices: List[int],
        seed: int = 10000,
    ):
        self.family_map = dict(family_map)
        self.params = dict(lgbm_params)
        self.cat_indices = list(cat_indices)
        self.seed = seed
        self.l0_model: Optional[lgb.LGBMClassifier] = None
        self.l1_family_model: Optional[lgb.LGBMClassifier] = None
        self.l2_models: Dict[str, lgb.LGBMClassifier] = {}
        self.families: List[str] = []
        self.family_classes: Dict[str, List[str]] = {}
        self.fit_seconds: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        weight_scheme: str,
        beta: Optional[float] = None,
        s: float = 1.0,
        preserve_l0_subclass_weights: bool = False,
    ):
        t0 = time.time()
        # 1. Level 0: Binary
        is_attack = (y_train != "Benign").astype(np.int32)
        if preserve_l0_subclass_weights:
            w_map_0 = class_weight_map(y_train, scheme=weight_scheme, beta=beta, s=s)
            sw_0 = sample_weights(y_train, w_map_0)
        else:
            y_binary = np.where(is_attack == 1, "Attack", "Benign")
            w_map_0 = class_weight_map(y_binary, scheme=weight_scheme, beta=beta, s=s)
            sw_0 = sample_weights(y_binary, w_map_0)

        self.l0_model = lgb.LGBMClassifier(**self._build_params(self.seed))
        self.l0_model.fit(
            X_train,
            is_attack,
            sample_weight=sw_0,
            categorical_feature=self.cat_indices if self.cat_indices else "auto",
        )

        # 2. Level 1: Family classifier on attacks
        attack_mask = is_attack == 1
        X_att = X_train[attack_mask]
        y_att = y_train[attack_mask]

        y_fam = np.array([self.family_map[c] for c in y_att], dtype=object)
        self.families = sorted(list(np.unique(y_fam)))
        fam_to_idx = {f: i for i, f in enumerate(self.families)}
        y_fam_idx = np.array([fam_to_idx[f] for f in y_fam], dtype=np.int32)

        w_map_fam = class_weight_map(y_fam, scheme=weight_scheme, beta=beta, s=s)
        sw_fam = sample_weights(y_fam, w_map_fam)

        self.l1_family_model = lgb.LGBMClassifier(**self._build_params(self.seed + 1))
        self.l1_family_model.fit(
            X_att,
            y_fam_idx,
            sample_weight=sw_fam,
            categorical_feature=self.cat_indices if self.cat_indices else "auto",
        )

        # 3. Level 2: Intra-family classifiers
        for fam in self.families:
            fam_mask = y_fam == fam
            classes_in_fam = sorted(list(np.unique(y_att[fam_mask])))
            self.family_classes[fam] = classes_in_fam

            if len(classes_in_fam) >= 2:
                X_sub = X_att[fam_mask]
                y_sub = y_att[fam_mask]
                c_to_idx = {c: i for i, c in enumerate(classes_in_fam)}
                y_sub_idx = np.array([c_to_idx[c] for c in y_sub], dtype=np.int32)

                w_map_sub = class_weight_map(y_sub, scheme=weight_scheme, beta=beta, s=s)
                sw_sub = sample_weights(y_sub, w_map_sub)

                sub_model = lgb.LGBMClassifier(**self._build_params(self.seed + 10 + len(self.l2_models)))
                sub_model.fit(
                    X_sub,
                    y_sub_idx,
                    sample_weight=sw_sub,
                    categorical_feature=self.cat_indices if self.cat_indices else "auto",
                )
                self.l2_models[fam] = sub_model

        self.fit_seconds = time.time() - t0
        return self

    def predict_l0_benign_prob(self, X: np.ndarray) -> np.ndarray:
        proba = self.l0_model.predict_proba(X)
        return proba[:, 0]

    def predict_attack_flow(self, X_flagged: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Hard routing on flows flagged as attack:
        Returns: (pred_families, pred_classes)
        """
        if len(X_flagged) == 0:
            return np.array([]), np.array([])

        # Predict family
        fam_proba = self.l1_family_model.predict_proba(X_flagged)
        pred_fam_idx = np.argmax(fam_proba, axis=1)
        pred_fam = np.array([self.families[i] for i in pred_fam_idx], dtype=object)

        pred_classes = np.empty(len(X_flagged), dtype=object)

        for fam in self.families:
            idx = np.where(pred_fam == fam)[0]
            if len(idx) == 0:
                continue
            classes_in_fam = self.family_classes[fam]
            if len(classes_in_fam) == 1:
                pred_classes[idx] = classes_in_fam[0]
            else:
                sub_model = self.l2_models[fam]
                sub_proba = sub_model.predict_proba(X_flagged[idx])
                sub_idx = np.argmax(sub_proba, axis=1)
                pred_classes[idx] = [classes_in_fam[i] for i in sub_idx]

        return pred_fam, pred_classes

    def _build_params(self, seed: int) -> Dict[str, Any]:
        return {
            "n_estimators": self.params.get("n_estimators", 150),
            "num_leaves": self.params.get("num_leaves", 63),
            "max_depth": self.params.get("max_depth", -1),
            "learning_rate": self.params.get("learning_rate", 0.05),
            "min_child_samples": self.params.get("min_child_samples", 20),
            "subsample": self.params.get("bagging_fraction", 0.8),
            "subsample_freq": 1 if self.params.get("bagging_fraction", 1.0) < 1.0 else 0,
            "colsample_bytree": self.params.get("feature_fraction", 0.8),
            "reg_lambda": self.params.get("lambda_l2", 1.0),
            "max_delta_step": self.params.get("max_delta_step", 0.0),
            "random_state": seed,
            "deterministic": True,
            "force_col_wise": True,
            "n_jobs": 4,
            "verbose": -1,
        }
