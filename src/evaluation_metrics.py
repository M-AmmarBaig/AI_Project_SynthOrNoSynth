"""Shared descriptive synthetic-table evaluator. No privacy or causal guarantees."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from .research_controls import tvd_similarity

def evaluate_full(real_tr, real_te, syn_df, cat_cols, num_cols, target_col, inv_fn, ceiling_auc, seed_df=None):
    cols = cat_cols + num_cols
    if len(syn_df) < 10:
        return {'N': len(syn_df), '1D KS': np.nan, '1D TVD': np.nan, '2D Corr Err': np.nan,
                'Var Ratio': np.nan, 'Inv Viol %': np.nan, 'Dup %': np.nan, 'DCR Med': np.nan,
                'Prev Err %': np.nan, 'TSTR AUC': np.nan, 'Brier': np.nan, 'AUC Ret %': np.nan}

    # 1. Scale-dependent 1D marginal similarity
    ks_sim = np.mean([1 - stats.ks_2samp(real_tr[c], syn_df[c]).statistic for c in num_cols])
    if cat_cols:
        tvds = []
        for c in cat_cols:
            pr = real_tr[c].value_counts(normalize=True)
            ps = syn_df[c].value_counts(normalize=True).reindex(pr.index, fill_value=0.0)
            tvds.append(tvd_similarity(real_tr[c], syn_df[c]))
        tvd_sim = np.mean(tvds)
    else:
        tvd_sim = np.nan

    # 2. Scale-invariant 2D Spearman correlation Frobenius error
    R_real = real_tr[num_cols].corr(method='spearman').fillna(0).values
    R_syn = syn_df[num_cols].corr(method='spearman').fillna(0).values
    corr_err = np.linalg.norm(R_real - R_syn, ord='fro')

    # 3. Mean Standard-Deviation Ratio (sigma_syn / sigma_real; ideal = 1.0)
    var_ratio = np.mean([syn_df[c].std() / (real_tr[c].std() + 1e-9) for c in num_cols if c != target_col])

    # 4. Domain Invariant Violation % & Within-Synthetic Exact Duplicate Rate %
    inv_viol = inv_fn(syn_df).mean() * 100
    dup_pct = (1.0 - len(syn_df[cols].drop_duplicates()) / len(syn_df)) * 100

    # 5. Descriptive nearest-record distance, not a privacy guarantee: Distance to Closest Record (DCR median vs real train)
    feat_num = [c for c in num_cols if c != target_col]
    distance_steps = [('num', StandardScaler(), feat_num)]
    if cat_cols:
        distance_steps.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols))
    distance_prep = ColumnTransformer(distance_steps)
    Z_real = distance_prep.fit_transform(real_tr)
    Z_syn = distance_prep.transform(syn_df)
    nearest = cdist(Z_syn, Z_real, metric='euclidean').min(axis=1)
    dcr_med = float(np.median(nearest))
    train_hash = pd.util.hash_pandas_object(real_tr[cols], index=False)
    syn_hash = pd.util.hash_pandas_object(syn_df[cols], index=False)
    exact_train_pct = syn_hash.isin(train_hash).mean() * 100

    # 6. Downstream TSTR ROC-AUC, Brier Score & Target Prevalence Error
    transformers = [('num', StandardScaler(), feat_num)]
    if cat_cols:
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols))
    prep = ColumnTransformer(transformers)

    if syn_df[target_col].nunique() < 2 or syn_df[target_col].value_counts().min() < 2:
        tstr_auc, brier = np.nan, np.nan
    else:
        X_tr, X_te = prep.fit_transform(syn_df), prep.transform(real_te)
        clf = LogisticRegression(max_iter=1000).fit(X_tr, syn_df[target_col])
        probs = clf.predict_proba(X_te)[:, 1]
        tstr_auc = roc_auc_score(real_te[target_col], probs)
        brier = brier_score_loss(real_te[target_col], probs)

    prev_err = abs(syn_df[target_col].mean() - real_tr[target_col].mean()) * 100

    return {
        'N': len(syn_df),
        '1D KS': round(ks_sim, 3),
        '1D TVD': round(tvd_sim, 3) if not np.isnan(tvd_sim) else np.nan,
        '2D Corr Err': round(corr_err, 2),
        'Var Ratio': round(var_ratio, 2),
        'Inv Viol %': round(inv_viol, 2),
        'Dup %': round(dup_pct, 2),
        'DCR Med': round(dcr_med, 2),
        'DCR P01': float(np.quantile(nearest, 0.01)),
        'Exact Train Match %': exact_train_pct,
        'Corr RMSE': corr_err / len(num_cols),
        'Prev Err %': round(prev_err, 2),
        'TSTR AUC': round(tstr_auc, 3),
        'Brier': round(brier, 3),
        'AUC Ret %': round(tstr_auc / ceiling_auc * 100, 1)
    }
