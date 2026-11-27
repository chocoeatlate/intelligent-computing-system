from pathlib import Path
import argparse,shutil,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=a.root;o=a.output
for x in ['figures','tables','evidence']:(o/x).mkdir(parents=True,exist_ok=True)
for folder in ['figures','tables']:
 for f in (r/'results'/folder).iterdir():
  if f.is_file():shutil.copy2(f,o/folder/f.name)
shutil.copy2(r/'data/splits.json',o/'evidence/splits.json')
shutil.copy2(r/'results/training_budget.json',o/'evidence/training_budget.json')
for name in ['error_analysis.json','fixed_budget.json','report_summary.json','summary.csv','selection.json','environment.json','verification.json','smoke.json','calibration_selection.json','layer_sparsity.csv','data_profile.json']:
 shutil.copy2(r/'results'/name,o/'evidence'/name)
files={str(p.relative_to(o)):hashlib.sha256(p.read_bytes()).hexdigest() for p in o.rglob('*') if p.is_file() and p.name!='SHA256.json'}
(o/'evidence/SHA256.json').write_text(json.dumps(files,indent=2))
print('REPORT BUNDLE:',o)
