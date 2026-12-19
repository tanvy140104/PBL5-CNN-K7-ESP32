"""Run on Jetson: create local credentials without echoing the password (Python 3.6+)."""
import getpass,json,os
from pathlib import Path
root=Path(__file__).resolve().parent
path=root/'firebase_jetson.json'
if path.exists():
    raise SystemExit('Config already exists; edit it locally instead of overwriting.')
config=json.loads((root/'firebase_jetson.example.json').read_text(encoding='utf-8'))
config['email']=input('Firebase email: ').strip()
config['password']=getpass.getpass('Firebase password (hidden): ')
if not config['email'] or not config['password']:
    raise SystemExit('Missing email or password.')
fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,'w') as output:
    json.dump(config,output,indent=2)
print('Created firebase_jetson.json locally. Do not upload this file to GitHub.')
