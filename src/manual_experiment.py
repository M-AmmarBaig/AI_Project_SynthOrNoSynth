"""Export identical prompts and import user-collected chat responses with provenance.

This does not connect accounts, automate chat websites, or claim API equivalence.
python -m src.manual_experiment export --domain marketing --model-label 'GPT-6.2 Astra' --effort max
python -m src.manual_experiment import --manifest PATH --response PATH
"""
import argparse
import ast
import csv
from datetime import datetime, timezone
import io
import json
import re
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from .research_controls import ROOT, cache_fingerprint, validate_schema, parse_response


def export(args):
    folder = ROOT/'outputs/manual_experiments'/str(uuid.uuid4())
    folder.mkdir(parents=True)
    notebook = json.loads((ROOT/'notebooks/04_OpenRouter_LLM_Synthesis.ipynb').read_text(encoding='utf-8'))
    source = ast.parse(''.join(notebook['cells'][3]['source']))
    schema = next(n for n in source.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SCHEMAS' for t in n.targets))
    data_root = ROOT/'outputs/known_data_v2/data/processed'
    ns = {'np': np, 'pd': pd}
    for domain, variable in [('marketing','mkt_train'),('framingham','fram_train'),('airline','air_train')]:
        ns[variable] = pd.read_csv(data_root/f'{domain}_train.csv')
    exec(compile(ast.Module(body=[schema], type_ignores=[]), 'schemas', 'exec'), ns)
    ns['SEED_ROWS'] = {}
    for domain, cfg in ns['SCHEMAS'].items():
        data, target = cfg['train'], cfg['target']
        ns['SEED_ROWS'][domain] = pd.concat([data[data[target] == 0].sample(3, random_state=42), data[data[target] == 1].sample(2, random_state=42)])[cfg['cat_cols']+cfg['num_cols']]
    tree = ast.parse(''.join(notebook['cells'][5]['source']))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['make_persona_seeds','build_prompt']]
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'prompts', 'exec'), ns)
    prompt = ns['build_prompt'](args.domain, args.regime, args.rows, args.batch, include_rules=not args.without_rules)
    (folder/'prompt.txt').write_text(prompt, encoding='utf-8')
    manifest = {'domain': args.domain, 'regime': args.regime, 'requested_rows': args.rows,
                'batch': args.batch, 'model_label': args.model_label, 'effort': args.effort,
                'explicit_rule_instructions': not args.without_rules,
                'collection_method': 'manual_chat', 'model_identity': 'user_reported',
                'temperature': 'uncontrolled_in_chat', 'tools': 'disable_web_and_memory_where_possible',
                'prompt_hash': cache_fingerprint(prompt=prompt), 'prompt': prompt,
                'training_csv_hash': cache_fingerprint(csv=ns['SCHEMAS'][args.domain]['train'].to_csv(index=False)),
                'created_utc': datetime.now(timezone.utc).isoformat()}
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(folder/'prompt.txt')


def import_response(args):
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    folder = manifest_path.parent
    if (folder/'response_raw.txt').exists():
        raise ValueError('A response is already recorded for this task; export a new task for another draw.')
    text = args.response.read_text(encoding='utf-8-sig')
    data, rejected = parse_response(text, manifest['domain'])
    (folder/'response_raw.txt').write_text(text, encoding='utf-8')
    data.to_csv(folder/'valid.csv', index=False)
    rejected.to_csv(folder/'rejected.csv', index=False)
    manifest.update({'candidate_rows': len(data)+len(rejected), 'valid_rows': len(data),
                     'response_hash': cache_fingerprint(response=text),
                     'recorded_utc': datetime.now(timezone.utc).isoformat()})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Score against the corrected run only if the exact training population matches.
    from .benchmark_domains import get_domains
    from .evaluation_metrics import evaluate_full
    cfg = get_domains(ROOT/'outputs/known_data_v2/data/processed')[manifest['domain']]
    if cache_fingerprint(csv=cfg['train'].to_csv(index=False)) != manifest['training_csv_hash']:
        raise ValueError('Response preserved, but training data changed; evaluation requires the original run.')
    n = min(150, len(data))
    scores = []
    if n >= 50:
        for seed in [11, 23, 42, 67, 89]:
            for source, sample in [('synthetic', data.sample(n=n, random_state=seed)),
                                   ('real_same_N', cfg['train'].sample(n=n, random_state=seed))]:
                metrics = evaluate_full(cfg['train'], cfg['test'], sample, cfg['cat'], cfg['num'],
                                        cfg['target'], cfg['inv'], 1.)
                scores.append({'source': source, 'seed': seed, **metrics})
        pd.DataFrame(scores).to_csv(folder/'evaluation.csv', index=False)
    else:
        (folder/'evaluation_status.txt').write_text('Insufficient valid rows: need at least 50. No performance score assigned.')
    print(f'Recorded {len(data)}/{len(data)+len(rejected)} schema-valid rows in {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    export_parser = subs.add_parser('export')
    export_parser.add_argument('--domain', choices=['marketing','framingham','airline'], required=True)
    export_parser.add_argument('--model-label', required=True)
    export_parser.add_argument('--effort', required=True)
    export_parser.add_argument('--regime', choices=['r1_zeroshot','r2_fewshot'], default='r1_zeroshot')
    export_parser.add_argument('--rows', type=int, default=75)
    export_parser.add_argument('--batch', type=int, default=0)
    export_parser.add_argument('--without-rules', action='store_true')
    import_parser = subs.add_parser('import')
    import_parser.add_argument('--manifest', type=Path, required=True)
    import_parser.add_argument('--response', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'export':
        if args.rows < 1 or args.batch < 0:
            parser.error('rows must be positive and batch nonnegative')
        export(args)
    else:
        import_response(args)


if __name__ == '__main__':
    main()
