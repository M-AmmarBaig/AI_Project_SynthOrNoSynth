"""Shared dataset definitions; empirical rules are not universal laws."""
import pandas as pd
from pathlib import Path

def get_domains(data_root):
    data_root = Path(data_root)
    mkt_tr = pd.read_csv(data_root / 'marketing_train.csv')
    mkt_te = pd.read_csv(data_root / 'marketing_test.csv')
    fram_tr = pd.read_csv(data_root / 'framingham_train.csv')
    fram_te = pd.read_csv(data_root / 'framingham_test.csv')
    air_tr = pd.read_csv(data_root / 'airline_train.csv')
    air_te = pd.read_csv(data_root / 'airline_test.csv')

    def mkt_inv(d):
        low = d['Income'] < 30000
        sz = (low & (d['MntWines'] > 300)) | (low & (d['MntMeatProducts'] > 300)) | (low & (d['MntGoldProds'] > 270))
        tot = d[['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']].sum(axis=1)
        return sz | (tot > 0.40 * d['Income'])

    def fram_inv(d):
        return (d['sysBP'] <= d['diaBP']) | ((d['currentSmoker'] == 0) & (d['cigsPerDay'] > 0)) | ((d['currentSmoker'] == 1) & (d['cigsPerDay'] == 0))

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
        'framingham': {
            'label': 'Framingham (Clinical)', 'train': fram_tr, 'test': fram_te, 'target': 'TenYearCHD', 'inv': fram_inv,
            'cat': [], 'num': list(fram_tr.columns)
        },
        'airline': {
            'label': 'Airline (Likert Survey)', 'train': air_tr, 'test': air_te, 'target': 'Satisfied', 'inv': air_inv,
            'cat': ['Gender', 'Customer Type', 'Type of Travel', 'Class'],
            'num': [c for c in air_tr.columns if c not in ['Gender', 'Customer Type', 'Type of Travel', 'Class']]
        }
    }



    return DOMAINS
