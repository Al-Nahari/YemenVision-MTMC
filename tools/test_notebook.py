import json
p = 'NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb'
nb = json.load(open(p, encoding='utf-8'))
print('Notebook valid')
print('Total cells:', len(nb['cells']))
print('Code cells:', sum(1 for c in nb['cells'] if c['cell_type']=='code'))
print('Markdown cells:', sum(1 for c in nb['cells'] if c['cell_type']=='markdown'))
print()
has_file = False
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    if '__file__' in src:
        has_file = True
        print('WARNING Cell', i, 'still uses __file__:', src.strip().splitlines()[0][:60])
if not has_file:
    print('OK No __file__ usage found — notebook is robust for Colab/local')
print()
print('Stages:')
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'markdown':
        src = ''.join(c.get('source', []))
        for line in src.splitlines():
            if line.startswith('##') and any(ch in line for ch in ['٥','٦','٧','٨','٩','⑩','⑪','⑫','٣','٤','١','٢']):
                print(' Cell', i, ':', line.strip())
                break
