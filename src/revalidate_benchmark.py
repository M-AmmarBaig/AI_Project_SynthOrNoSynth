"""Offline retrospective audit. Does not overwrite original experiments or call APIs.

Run from repository root: python -m src.revalidate_benchmark
Repeated subsampling measures conditional sampling variability, NOT independent
generation variability or a confidence interval over LLM providers.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from .research_controls import ROOT, model_registry, validate_schema, tvd_similarity


def main():
    from .benchmark_domains import get_domains
    from .evaluation_metrics import evaluate_full
    domains = get_domains(ROOT/'data/processed')
    evaluate = evaluate_full
    rows, audits = [], []
    for domain, cfg in domains.items():
        tr, te = cfg['train'], cfg['test']
        cols = cfg['cat'] + cfg['num']
        # Saved generators saw the old train split. Exclude overlapping TEST
        # profiles without pretending they were retrained on a new split.
        train_hash = pd.util.hash_pandas_object(tr[cols], index=False)
        test_hash = pd.util.hash_pandas_object(te[cols], index=False)
        overlap = test_hash.isin(train_hash)
        te = te.loc[~overlap].copy()
        candidates = {}
        for name in ['naive_independent', 'gaussian_copula', 'bayesian_network', 'deep_tvae']:
            candidates[name] = pd.read_csv(ROOT/f'data/synthetic_stage1/{domain}_{name}_n300.csv')
        for key in model_registry(False):
            for regime in ['r1_zeroshot', 'r2_fewshot', 'r2_curated']:
                path = ROOT/f'data/synthetic_llm/{domain}_{key}_{regime}.csv'
                if path.exists():
                    candidates[f'{key}/{regime}'] = pd.read_csv(path)
        for name, original in candidates.items():
            valid, reasons = validate_schema(original, domain)
            clean = original.loc[valid].copy()
            audits.append({'domain': domain, 'method': name, 'parsed_rows': len(original),
                           'valid_rows': len(clean), 'rejected_rows': int((~valid).sum()),
                           'excluded_test_overlap': int(overlap.sum()),
                           'field_failures': json.dumps(reasons.sum().to_dict())})
            for arm in ['schema_only', 'same_empirical_rule_filter']:
                data = clean if arm == 'schema_only' else clean.loc[~cfg['inv'](clean)]
                n = min(150, len(data))
                if n < 50:
                    rows.append({'domain': domain, 'method': name, 'arm': arm,
                                 'status': 'insufficient_valid_rows', 'N': n})
                    continue
                for seed in [11, 23, 42, 67, 89]:
                    syn = data.sample(n=n, random_state=seed)
                    real = tr[cols].sample(n=n, random_state=seed)
                    a = evaluate(tr, te, syn, cfg['cat'], cfg['num'], cfg['target'], cfg['inv'], 1.)
                    b = evaluate(tr, te, real, cfg['cat'], cfg['num'], cfg['target'], cfg['inv'], 1.)
                    rows.append({'domain': domain, 'method': name, 'arm': arm,
                                 'seed': seed, 'status': 'retrospective', 'N': n,
                                 'test_N': len(te), 'auc': a['TSTR AUC'],
                                 'real_same_N_auc': b['TSTR AUC'],
                                 'auc_difference': a['TSTR AUC']-b['TSTR AUC'],
                                 'brier': a['Brier'], 'prevalence_error_pp': a['Prev Err %'],
                                 'correlation_error': a['2D Corr Err'],
                                 'empirical_rule_fail_pct': a['Inv Viol %']})
    out = ROOT/'outputs/tables'
    pd.DataFrame(audits).to_csv(out/'schema_validation_audit.csv', index=False)
    result = pd.DataFrame(rows)
    result.to_csv(out/'retrospective_matched_draws.csv', index=False)
    result[result.status == 'retrospective'].groupby(['domain','method','arm']).agg(
        draws=('seed','count'), N=('N','first'), auc_mean=('auc','mean'),
        auc_subsample_sd=('auc','std'), paired_auc_difference=('auc_difference','mean'),
        brier_mean=('brier','mean')).reset_index().to_csv(out/'retrospective_summary.csv', index=False)
    print(f'Wrote {len(audits)} schema audits and {len(result)} draw/status rows. No API calls.')


if __name__ == '__main__':
    main()
