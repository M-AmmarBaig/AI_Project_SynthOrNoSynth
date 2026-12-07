"""Shared dataset definitions; empirical rules are not universal laws."""
import pandas as pd
from pathlib import Path

def get_domains(data_root=Path("data/real")):
    data_root = Path(data_root)
    mkt_tr = pd.read_csv(data_root / 'marketing' / 'marketing_train.csv')
    mkt_te = pd.read_csv(data_root / 'marketing' / 'marketing_test.csv')
    air_tr = pd.read_csv(data_root / 'airline' / 'airline_train.csv')
    air_te = pd.read_csv(data_root / 'airline' / 'airline_test.csv')

    def mkt_inv(d):
        low = d['Income'] < 30000
        sz = (low & (d['MntWines'] > 300)) | (low & (d['MntMeatProducts'] > 300)) | (low & (d['MntGoldProds'] > 270))
        tot = d[['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']].sum(axis=1)
        return sz | (tot > 0.40 * d['Income'])

    def air_inv(d):
        return (d['Departure Delay in Minutes'] - d['Arrival Delay in Minutes'] > 60)

    DOMAINS = {
        'marketing': {
            'label': 'Marketing (Retail)', 'train': mkt_tr, 'test': mkt_te, 'target': 'Response', 'inv': mkt_inv,
            'cat': ['Education', 'Marital_Status'],
            'num': ['Age', 'Income', 'Kidhome', 'Teenhome', 'Recency',
                    'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds',
                    'NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumWebVisitsMonth', 'Response']
        },
        'airline': {
            'label': 'Airline (Likert Survey)', 'train': air_tr, 'test': air_te, 'target': 'Satisfied', 'inv': air_inv,
            'cat': ['Gender', 'Customer Type', 'Type of Travel', 'Class'],
            'num': [c for c in air_tr.columns if c not in ['Gender', 'Customer Type', 'Type of Travel', 'Class']]
        }
    }



    return DOMAINS
