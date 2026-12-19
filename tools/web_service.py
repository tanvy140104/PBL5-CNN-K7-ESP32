"""Start the local report web with process identity checks; no PowerShell script policy changes."""
import argparse,json,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def health():
    try:
        with urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=3) as response:return json.load(response)
    except (OSError,ValueError):return None


def owner():
    # Inventory-only built-in commands; no .ps1 execution or policy modification.
    command="""$connection=Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if($connection){$child=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$connection.OwningProcess);$parent=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$child.ParentProcessId);[pscustomobject]@{child_pid=$child.ProcessId;child_command=$child.CommandLine;parent_pid=$parent.ProcessId;parent_executable=$parent.ExecutablePath;parent_command=$parent.CommandLine} | ConvertTo-Json -Compress}
exit 0"""
    result=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True)
    return json.loads(result.stdout) if result.stdout.strip() else None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['full','monitor'],default='full');parser.add_argument('--restart',action='store_true');args=parser.parse_args()
    existing=health();expected=None
    registry=ROOT/'integration/active_model.json'
    if registry.is_file():expected=json.loads(registry.read_text(encoding='utf-8')).get('run_id')
    if existing and not args.restart:
        correct_mode=bool(existing.get('local_inference_available'))==(args.mode=='full')
        correct_model=args.mode!='full' or existing.get('model',{}).get('run_id')==(expected or 'HF-014')
        if correct_mode and correct_model:print(json.dumps({'status':'ALREADY_READY','mode':args.mode}));return
    current=owner()
    if current:
        executable=Path(current.get('parent_executable') or '').resolve()
        if executable!=(ROOT/'CNN/.venv/Scripts/python.exe').resolve() or 'integration' not in (current.get('child_command') or '') or 'local_server.py' not in (current.get('child_command') or ''):
            raise SystemExit('Port 8765 belongs to an unrecognized process; left untouched.')
        subprocess.run(['taskkill','/PID',str(int(current['parent_pid'])),'/T','/F'],capture_output=True,check=True)
        time.sleep(.5)
    script='CHAY_WEB_DIEU_KHIEN.cmd' if args.mode=='full' else 'CHAY_WEB_JETSON.cmd'
    subprocess.run(['wt.exe','new-tab','--title','PBL5 - Web '+args.mode,'-d',str(ROOT),'cmd.exe','/k',script],check=True)
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        state=health()
        if state and bool(state.get('local_inference_available'))==(args.mode=='full'):
            if args.mode=='full' and state.get('model',{}).get('run_id')!=(expected or 'HF-014'):
                raise SystemExit('Web loaded a different model; inspect the active registry and terminal.')
            actual=owner()
            if actual:(ROOT/'integration/checks/web_esp_jetson.pid').write_text(str(actual['parent_pid']),encoding='ascii')
            print(json.dumps({'status':'READY','mode':args.mode,'model':state.get('model',{})},ensure_ascii=False,indent=2));return
        time.sleep(.5)
    raise SystemExit('Web is still loading; inspect its dedicated terminal.')

if __name__=='__main__':main()
