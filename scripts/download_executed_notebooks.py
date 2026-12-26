"""Retrieve original Kaggle notebook sources and inspect saved cell outputs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
import requests
OUT=ROOT/'results/notebooks'
OUT.mkdir(parents=True,exist_ok=True)
JOBS=[(1,'shopwise-ai-1',1,339476774),(2,'shop-wise-ai-2',3,356929287),
      (3,'shopwise-ai-3',3,356913191),(4,'shop-wiseai-4',2,356996130)]

def fetch(job):
    number,slug,version,kernel_version_id=job
    metadata=requests.get(f'https://www.kaggle.com/api/v1/kernels/pull/pranavkumar2007/{slug}',timeout=45)
    metadata.raise_for_status()
    returned_version=metadata.json()['metadata']['currentVersionNumber']
    assert returned_version==version, f'Latest public version changed for notebook {number}'
    url=f'https://www.kaggle.com/kernels/scriptcontent/{kernel_version_id}/download'
    response=requests.get(url,timeout=90)
    response.raise_for_status()
    notebook=response.json()
    assert notebook.get('nbformat')==4 and isinstance(notebook.get('cells'),list)
    cells=[c for c in notebook['cells'] if c['cell_type']=='code']
    outputs=[o for c in cells for o in c.get('outputs',[])]
    assert outputs, f'Notebook {number} export contains no saved outputs'
    assert not any(o.get('output_type')=='error' for o in outputs)
    name=f'ShopWiseAI-{number}-v{version}-executed.ipynb'
    file=OUT/name
    file.write_bytes(response.content)
    record={'file':name,'source':f'https://www.kaggle.com/code/pranavkumar2007/{slug}',
            'requested_version':version,'returned_version':returned_version,
            'kernel_version_id':kernel_version_id,'download_url':url,
            'code_cells':len(cells),'cells_with_outputs':sum(bool(c.get('outputs')) for c in cells),
            'output_blocks':len(outputs),'error_outputs':sum(o.get('output_type')=='error' for o in outputs),
            'plot_outputs':sum('image/png' in o.get('data',{}) or 'image/svg+xml' in o.get('data',{}) for o in outputs),
            'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    print(json.dumps(record),flush=True)
    return record

if __name__=='__main__':
    records,errors=[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(fetch,j):j for j in JOBS}
        for future in as_completed(futures):
            try: records.append(future.result())
            except Exception as exc:
                errors.append({'notebook':futures[future][0],'error':f'{type(exc).__name__}: {exc}'})
                print(f"FAILED notebook {futures[future][0]}: {type(exc).__name__}",flush=True)
    (OUT/'notebook_manifest.json').write_text(json.dumps({'files':records,'errors':errors},indent=2)+'\n',encoding='utf-8')
    raise SystemExit(bool(errors))
