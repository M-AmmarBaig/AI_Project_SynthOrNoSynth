"""Run corrected known-data experiments in an isolated output tree (no API calls)."""
import json
import os
from pathlib import Path
import shutil
import sys
from .research_controls import ROOT


def main():
    destination = ROOT/'outputs/known_data_v2'
    if (destination/'manifest.json').exists():
        raise RuntimeError('Completed run exists. Preserve it before starting another run.')
    for folder in ['notebooks','data/raw','data/processed','data/synthetic_stage1',
                   'outputs/figures','outputs/tables']:
        (destination/folder).mkdir(parents=True, exist_ok=True)
    for name in ['marketing_campaign.csv','framingham_heart.csv','airline_passenger_satisfaction.csv']:
        shutil.copy2(ROOT/'data/raw'/name, destination/'data/raw'/name)
    sys.path.insert(0, str(ROOT))
    os.environ['MPLBACKEND'] = 'Agg'
    os.chdir(destination/'notebooks')
    import matplotlib.pyplot as plt
    completed = []
    for name in ['01_DataAudit_Cleaning.ipynb','02_Stage1_Synthesis.ipynb','03_MultiDomain_Baselines.ipynb']:
        notebook = json.loads((ROOT/'notebooks'/name).read_text(encoding='utf-8'))
        namespace = {'display': lambda *args: None, '__name__': '__main__'}
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                print(f'{name} cell {i}', flush=True)
                exec(compile(''.join(cell['source']), f'{name}:cell{i}', 'exec'), namespace)
                plt.close('all')
        completed.append(name)
    (destination/'manifest.json').write_text(json.dumps({
        'protocol': 'known_data_v2', 'notebooks': completed,
        'independent_generation_repeats': 1,
        'limitations': ['single generator seed', 'empirical constraints are assumptions',
                        'does not validate new product interest'],
        'legacy_artifacts_overwritten': False}, indent=2))
    print(f'Completed isolated run: {destination}')


if __name__ == '__main__':
    main()
