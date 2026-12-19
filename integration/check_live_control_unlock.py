"""Verify control UI against live ESP telemetry; never send output commands."""
import base64,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
from check_browser import CDP,wait_for

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=ROOT/'integration/checks'
    profile=Path(tempfile.mkdtemp(prefix='live_unlock_',dir=checks))
    log=(checks/'live_unlock_chrome.log').open('w',encoding='utf-8')
    process=subprocess.Popen(['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless=new',
        '--no-first-run','--no-default-browser-check','--disable-background-networking','--remote-debugging-port=0',
        '--user-data-dir='+str(profile),'about:blank'],stdout=subprocess.DEVNULL,stderr=log)
    client=None
    try:
        deadline=time.monotonic()+20
        while not (profile/'DevToolsActivePort').exists():
            if time.monotonic()>deadline:raise TimeoutError('Chrome did not start')
            time.sleep(.2)
        port=(profile/'DevToolsActivePort').read_text().splitlines()[0]
        pages=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json'))
        client=CDP(next(x['webSocketDebuggerUrl'] for x in pages if x['type']=='page'))
        client.call('Runtime.enable')
        client.call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        client.call('Page.navigate',{'url':'http://127.0.0.1:8765/'})
        wait_for(client,"typeof document.getElementById('espEnableControl')?.onclick === 'function' && document.querySelector('.control-card').contains(document.getElementById('espEnableControl'))")
        assert client.evaluate("document.querySelector('.control-card').contains(document.getElementById('espEnableControl'))")
        client.evaluate("(()=>{\n          const originalFetch = window.fetch;\n          window.controlTestPosts = [];\n          window.fetch = function(input, init) {\n            const path = new URL(typeof input === 'string' ? input : input.url, location.href).pathname;\n            if (init?.method === 'POST') window.controlTestPosts.push(path);\n            if (path === '/api/device/command') throw new Error('Live test never sends output commands');\n            return originalFetch.apply(this, arguments);\n          };\n        })()")
        client.evaluate("document.getElementById('espEnableControl').click()")
        wait_for(client,"!document.getElementById('espEnableControl').disabled && document.getElementById('espControlStatus').textContent === 'ĐÃ MỞ ĐIỀU KHIỂN'")
        state=client.evaluate("(async()=>await(await fetch('/api/device')).json())()")
        assert state['online'] and state['firmware_ready'] and state['can_command']
        enabled=client.evaluate("Object.fromEntries(['pumpOnBtn','pumpOffBtn','buzzerOnBtn','buzzerOffBtn','manualOnBtn','manualOffBtn','resetBtnCmd'].map(id=>[id,!document.getElementById(id).disabled]))")
        assert enabled['manualOnBtn'] and enabled['resetBtnCmd']
        if state['sensor']['mode']=='SAFE':assert all(enabled.values())
        client.evaluate("document.querySelector('.control-card').scrollIntoView({block:'start'})")
        screenshot=client.call('Page.captureScreenshot',{'format':'png'})
        (checks/'live_control_unlocked.png').write_bytes(base64.b64decode(screenshot['data']))
        posts=client.evaluate('window.controlTestPosts')
        assert '/api/device/command' not in posts
        report={'status':'PASS','checked_at_unix_ms':round(time.time()*1000),
            'ESP_online':state['online'],'firmware_ready':state['firmware_ready'],
            'ESP_mode':state['sensor']['mode'],'armed_in_test_session':state['armed'],
            'can_command':state['can_command'],'enabled_buttons':enabled,
            'local_post_paths':posts,'actuator_commands_sent':0,
            'user_browser_session_modified':False,'ui_errors':client.errors}
        assert not client.errors,client.errors
        (checks/'live_control_unlock.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        if client:
            try:
                client.evaluate("(async()=>{await fetch('/api/device/arm',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({enabled:false})});await fetch('/api/device/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:'offline'})});})()")
                client.call('Browser.close')
            except (EOFError,OSError,RuntimeError):pass
            client.socket.close()
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);log.close()
        target=profile.resolve()
        if target.is_relative_to(checks.resolve()) and target.name.startswith('live_unlock_'):
            shutil.rmtree(target,ignore_errors=True)

if __name__=='__main__':main()
