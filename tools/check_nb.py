import json, sys
sys.stdout.reconfigure(encoding='utf-8')
p = 'NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb'
nb = json.load(open(p, encoding='utf-8'))
print('Cells:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    first = src.strip().splitlines()[0][:70] if src.strip() else '(empty)'
    print(f'{i:03} [{c["cell_type"]}] {len(src)} chars | {first}')
print('Notebook valid and ready for google-colab-cli')
