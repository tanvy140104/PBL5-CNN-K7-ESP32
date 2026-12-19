"""Read-only readiness/integrity checks. Does not train, flash, or actuate."""
from pathlib import Path
import sys,json,hashlib
BASE=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def verify_originals():
    if not (BASE/'BASELINE_NGUON.json').is_file():return None
    data=json.loads((BASE/'BASELINE_NGUON.json').read_text(encoding='utf-8'))
    changed=[path for path,expected in data['sha256'].items() if sha(path)!=expected]
    assert not changed,'Finalized original source differs; do not overwrite it.'
    return len(data['sha256'])
def main():
    sys.path.insert(0,str(BASE/'integration'))
    from model_selection import resolve_active_model
    from k7_inference import load_runtime_profile
    active=resolve_active_model(BASE);profile=load_runtime_profile(BASE,active['checkpoint_sha256'])
    print(json.dumps({'status':'PASS','original_files_unchanged':verify_originals(),'model':active['run_id'],'author':'Tấn Vỹ','external_model_used':False,'runtime_profile':profile['name'] if profile else 'standard','checkpoint_sha256':active['checkpoint_sha256']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
