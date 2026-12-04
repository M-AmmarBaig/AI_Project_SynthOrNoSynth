import unittest
import pandas as pd
from src.research_controls import grouped_split, cache_fingerprint, tvd_similarity, validate_schema, model_registry, parse_response, ROOT


class ControlsTest(unittest.TestCase):
    def test_grouped_split(self):
        data = pd.DataFrame({'ID': range(100), 'profile': [i//2 for i in range(100)]})
        train, test = grouped_split(data)
        self.assertFalse(set(train.profile) & set(test.profile))

    def test_cache_changes_with_prompt_and_model(self):
        a = cache_fingerprint(prompt='a', model='x')
        self.assertNotEqual(a, cache_fingerprint(prompt='b', model='x'))
        self.assertNotEqual(a, cache_fingerprint(prompt='a', model='y'))

    def test_new_categories_count(self):
        self.assertEqual(tvd_similarity(pd.Series(['a']), pd.Series(['b'])), 0)

    def test_invalid_binary_rejected(self):
        from src.research_controls import ROOT
        data = pd.read_csv(ROOT/'data/processed/framingham_train.csv').head(1).copy()
        data['male'] = 120
        valid, reasons = validate_schema(data, 'framingham')
        self.assertFalse(valid.iloc[0])
        self.assertTrue(reasons['male'].iloc[0])

    def test_paid_models_remain_registered(self):
        self.assertIn('kimi_k2_5', model_registry(enabled_only=False))

    def test_parser_retains_bad_binary_and_fractional_count_reasons(self):
        data = pd.read_csv(ROOT/'data/processed/framingham_train.csv').head(3).copy()
        data.iloc[1, data.columns.get_loc('male')] = 120
        data['cigsPerDay'] = data.cigsPerDay.astype(float)
        data.iloc[2, data.columns.get_loc('cigsPerDay')] = 1.5
        accepted, rejected = parse_response(data.to_csv(index=False), 'framingham')
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 2)
        self.assertIn('male', rejected.reason.iloc[0])

    def test_parser_rejects_wrong_header(self):
        with self.assertRaises(ValueError):
            parse_response('male,age\n0,35\n', 'framingham')

    def test_currency_can_have_cents(self):
        data = pd.read_csv(ROOT/'data/processed/marketing_train.csv').head(1).copy()
        data['Income'] = 50000.25
        valid, _ = validate_schema(data, 'marketing')
        self.assertTrue(valid.iloc[0])


if __name__ == '__main__':
    unittest.main()
