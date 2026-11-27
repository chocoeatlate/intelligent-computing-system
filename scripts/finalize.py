from pathlib import Path
import json,hashlib,datetime
r=Path(__file__).resolve().parents[1]
include=['src','configs','scripts','tests','data','artifacts','results','runs']
files={}
for name in include:
 for p in (r/name).rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json':
   files[str(p.relative_to(r))]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
manifest=dict(root=str(r),created=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files)
(r/'results/manifest.json').write_text(json.dumps(manifest,indent=2))
print('Manifest files:',len(files))
