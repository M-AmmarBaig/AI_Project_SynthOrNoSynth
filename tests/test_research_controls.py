import unittest
import pandas as pd

from src.core.benchmark_domains import get_domains
from src.core.research_controls import (
    ROOT,
    cache_fingerprint,
    grouped_split,
    parse_response,
    tvd_similarity,
    validate_schema,
)


class ControlsTest(unittest.TestCase):
    def test_grouped_split_prevents_profile_leakage(self):
        data = pd.DataFrame({'ID': range(100), 'profile': [i // 2 for i in range(100)]})
        train, test = grouped_split(data)
        self.assertFalse(set(train.profile) & set(test.profile))

    def test_cache_changes_with_prompt_and_model(self):
        a = cache_fingerprint(prompt='a', model='x')
        self.assertNotEqual(a, cache_fingerprint(prompt='b', model='x'))
        self.assertNotEqual(a, cache_fingerprint(prompt='a', model='y'))

    def test_new_categories_count_in_tvd(self):
        self.assertEqual(tvd_similarity(pd.Series(['a']), pd.Series(['b'])), 0)

    def test_real_splits_have_zero_profile_overlap(self):
        domains = get_domains(ROOT / 'data' / 'real')
        for domain, cfg in domains.items():
            cols = cfg['cat'] + cfg['num']
            tr_hash = pd.util.hash_pandas_object(cfg['train'][cols], index=False)
            te_hash = pd.util.hash_pandas_object(cfg['test'][cols], index=False)
            self.assertEqual(
                int(te_hash.isin(tr_hash).sum()),
                0,
                f"Detected train/test overlap in {domain}",
            )

    def test_invalid_binary_rejected_marketing(self):
        data = pd.read_csv(ROOT / 'data/real/marketing/marketing_train.csv').head(1).copy()
        data['Response'] = 120
        valid, reasons = validate_schema(data, 'marketing')
        self.assertFalse(valid.iloc[0])
        self.assertTrue(reasons['Response'].iloc[0])

    def test_invalid_binary_rejected_airline(self):
        data = pd.read_csv(ROOT / 'data/real/airline/airline_train.csv').head(1).copy()
        data['Satisfied'] = 5
        valid, reasons = validate_schema(data, 'airline')
        self.assertFalse(valid.iloc[0])
        self.assertTrue(reasons['Satisfied'].iloc[0])

    def test_parser_retains_bad_binary_and_fractional_count_reasons(self):
        cfg = get_domains(ROOT / 'data' / 'real')['marketing']
        cols = cfg['cat'] + cfg['num']
        data = cfg['train'][cols].head(3).copy()
        data.iloc[1, data.columns.get_loc('Response')] = 120
        data['Kidhome'] = data['Kidhome'].astype(float)
        data.iloc[2, data.columns.get_loc('Kidhome')] = 1.5
        accepted, rejected = parse_response(data.to_csv(index=False), 'marketing')
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 2)
        self.assertIn('Response', rejected.reason.iloc[0])
        self.assertIn('Kidhome', rejected.reason.iloc[1])

    def test_parser_rejects_wrong_header(self):
        with self.assertRaises(ValueError):
            parse_response('Age,Income\n35,50000\n', 'marketing')
        with self.assertRaises(ValueError):
            parse_response('Gender,Age\nMale,35\n', 'airline')

    def test_currency_can_have_cents(self):
        data = pd.read_csv(ROOT / 'data/real/marketing/marketing_train.csv').head(1).copy()
        data['Income'] = 50000.25
        valid, _ = validate_schema(data, 'marketing')
        self.assertTrue(valid.iloc[0])

    def test_all_part_a_synthetic_files_exist(self):
        syn_root = ROOT / 'data/synthetic/part_a'
        classical = ['naive_independent', 'stratified', 'gaussian_copula', 'bayesian_network', 'deep_tvae']
        llms = ['gpt', 'nemotron', 'qwenmax']
        regimes = ['r1_zeroshot', 'r2_fewshot']
        for domain in ('marketing', 'airline'):
            for method in classical:
                p = syn_root / 'classical' / f'{domain}_{method}_n300.csv'
                self.assertTrue(p.exists(), f'Missing {p}')
            for llm in llms:
                for regime in regimes:
                    p = syn_root / llm / f'{domain}_{regime}.csv'
                    self.assertTrue(p.exists(), f'Missing {p}')


if __name__ == '__main__':
    unittest.main()
