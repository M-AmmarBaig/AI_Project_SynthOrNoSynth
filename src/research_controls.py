"""Shared controls for the research notebooks; no network calls on import."""
import hashlib
import json
import csv
import io
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]


def model_registry(enabled_only=True):
    config = json.loads((ROOT / 'configs/models.json').read_text())
    models = {}
    for section in ('active_free_models', 'future_expansion_models', 'models'):
        for key, value in config.get(section, {}).items():
            if key in models:
                raise ValueError(f'Duplicate model key: {key}')
            models[key] = value
    return {k: v for k, v in models.items() if v.get('enabled', False) or not enabled_only}


def cache_fingerprint(**request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def grouped_split(frame, test_size=0.2, seed=42):
    """Keep identical non-ID profiles together. Group sizes may change split counts."""
    cols = [c for c in frame if c != 'ID']
    groups = pd.util.hash_pandas_object(frame[cols], index=False)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(frame, groups=groups))
    return frame.iloc[a].copy(), frame.iloc[b].copy()


def validate_schema(frame, domain):
    """Check declared schema bounds, distinct from empirical cross-field rules."""
    schemas = json.loads((ROOT / 'configs/schemas.json').read_text())
    schema = schemas[domain]
    reasons = pd.DataFrame(index=frame.index)
    for col, rule in schema.items():
        if col not in frame:
            reasons[col] = True
            continue
        if 'categories' in rule:
            reasons[col] = ~frame[col].isin(rule['categories'])
        else:
            value = pd.to_numeric(frame[col], errors='coerce')
            valid = np.isfinite(value) & value.between(rule['min'], rule['max'])
            if rule.get('integer'):
                valid &= value.eq(value.round())
            reasons[col] = ~valid
    return ~reasons.any(axis=1), reasons


def tvd_similarity(real, synthetic):
    p, q = real.value_counts(normalize=True), synthetic.value_counts(normalize=True)
    keys = p.index.union(q.index)
    return 1 - (p.reindex(keys, fill_value=0) - q.reindex(keys, fill_value=0)).abs().sum()/2


def parse_response(text, domain):
    """Parse CSV with an explicit header, retain every rejected row and reason."""
    schema = json.loads((ROOT/'configs/schemas.json').read_text())[domain]
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'^```(?:csv)?\s*|\s*```$', '', cleaned.strip())
    reader = csv.reader(io.StringIO(cleaned), strict=True)
    header = next(reader, [])
    header = [c.strip() for c in header]
    if len(header) != len(schema) or set(header) != set(schema):
        raise ValueError('Response header must contain exactly the declared columns, once each.')
    accepted, rejected = [], []
    for line, values in enumerate(reader, start=2):
        if not values:
            continue
        if len(values) != len(header):
            rejected.append({'line': line, 'reason': 'column_count', 'raw': json.dumps(values)})
            continue
        row = dict(zip(header, (v.strip() for v in values)))
        for col, rule in schema.items():
            if 'categories' in rule:
                canonical = {v.lower(): v for v in rule['categories']}
                row[col] = canonical.get(row[col].lower(), row[col])
            else:
                row[col] = pd.to_numeric(row[col], errors='coerce')
        valid, failures = validate_schema(pd.DataFrame([row]), domain)
        if valid.iloc[0]:
            accepted.append(row)
        else:
            rejected.append({'line': line, 'reason': ','.join(failures.columns[failures.iloc[0]]), 'raw': json.dumps(values)})
    return pd.DataFrame(accepted, columns=header), pd.DataFrame(rejected, columns=['line','reason','raw'])
