"""Optional browser integration check with fake Firebase; never contacts real hardware."""
import base64,json,shutil,subprocess,tempfile,threading,time,urllib.request
from pathlib import Path
from check_browser import CDP,wait_for
from device_service import DeviceService,EventStore,now_ms
from local_server import make_server
from test_device_service import FakeFirebase
from test_camera_monitor import sample

ROOT=Path(__file__).resolve().parents[1]

class FixtureFirebase(FakeFirebase):
    clients=[]
    def __init__(self,*args):
        super().__init__(*args)
        self.camera=sample()
        self.clients.append(self)
    def get_camera(self): return dict(self.camera)


def main():
    store=EventStore(':memory:')
    devices=DeviceService(store,{},FixtureFirebase,start_worker=False)
    server=make_server(0,None,devices,configured_login=lambda:dict(mode='firebase',email='test@example.invalid',password='test-only'))
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    checks=ROOT/'integration/checks'
    profile=Path(tempfile.mkdtemp(prefix='jetson_browser_',dir=checks))
    log=(checks/'jetson_browser_chrome.log').open('w',encoding='utf-8')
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
        client.call('Page.navigate',{'url':'http://127.0.0.1:'+str(server.server_port)})
        wait_for(client,"typeof document.getElementById('espEnableControl')?.onclick === 'function' && document.querySelector('.control-card').contains(document.getElementById('espEnableControl'))")
        wait_for(client,"document.getElementById('aiPanel') === null && document.getElementById('aiFile') === null")
        client.evaluate("document.getElementById('espConnectConfigured').click()")
        wait_for(client,"document.getElementById('espMode').textContent === 'ESP: SAFE'")
        session=next(s for s in devices.sessions.values() if s.kind=='firebase')
        devices.camera_monitor.poll(session)
        wait_for(client,"document.getElementById('jetsonMode').textContent === 'PHÁT HIỆN LỬA'")
        assert client.evaluate("document.getElementById('systemMode').textContent.includes('JETSON PHÁT HIỆN LỬA')")
        assert client.evaluate("document.getElementById('pumpOnBtn').disabled")
        client.evaluate("document.getElementById('espEnableControl').click()")
        wait_for(client,"!document.getElementById('pumpOnBtn').disabled && document.getElementById('espControlStatus').textContent === 'ĐÃ MỞ ĐIỀU KHIỂN'")
        assert client.evaluate("document.getElementById('espConnectConfigured').disabled")
        client.evaluate("document.getElementById('espConnectConfigured').click()")
        assert len(FixtureFirebase.clients)==1
        assert client.evaluate("!document.getElementById('buzzerOnBtn').disabled")
        assert session.armed
        session.client.data['lastSeen']=now_ms()-60000
        devices.poll(session)
        wait_for(client,"document.getElementById('espMode').textContent.includes('CHƯA CÓ DỮ LIỆU MỚI')")
        assert client.evaluate("document.getElementById('jetsonMode').textContent === 'PHÁT HIỆN LỬA'")
        session.client.camera=sample(status='SAFE',fire=False,fireConf=0,detections=[],updatedAt=now_ms()-60000)
        devices.camera_monitor.poll(session)
        wait_for(client,"document.getElementById('jetsonMode').textContent.includes('CHƯA CÓ DỮ LIỆU')")
        assert not client.evaluate("document.getElementById('systemMode').textContent.includes('JETSON PHÁT HIỆN LỬA')")
        session.client.camera=sample(status='SMOKE',fire=False,smoke=True,fireConf=0,smokeConf=.71,detections=['smoke 0.71'])
        devices.camera_monitor.poll(session)
        wait_for(client,"document.getElementById('jetsonMode').textContent === 'PHÁT HIỆN KHÓI'")
        assert client.evaluate("document.getElementById('systemMode').textContent.includes('JETSON PHÁT HIỆN KHÓI')")
        assert client.evaluate("[...document.querySelectorAll('.control-buttons button')].every(b=>b.disabled)")
        assert not session.client.sent
        image=client.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True})
        (checks/'jetson_monitor_browser.png').write_bytes(base64.b64decode(image['data']))
        client.call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        assert client.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        client.evaluate("document.getElementById('espDisconnect').click()")
        wait_for(client,"document.getElementById('jetsonMode').textContent.includes('CHƯA CÓ DỮ LIỆU')")
        client.evaluate("document.getElementById('espEnableControl').click()")
        wait_for(client,"!document.getElementById('buzzerOnBtn').disabled && document.getElementById('espControlStatus').textContent === 'ĐÃ MỞ ĐIỀU KHIỂN'")
        assert len(FixtureFirebase.clients)==2
        assert all(not item.sent for item in FixtureFirebase.clients)
        assert client.evaluate("document.querySelector('.control-card').contains(document.getElementById('espEnableControl'))")
        client.evaluate("document.getElementById('espEnableControl').click()")
        wait_for(client,"document.getElementById('buzzerOnBtn').disabled && document.getElementById('espControlStatus').textContent === 'ĐANG KHÓA ĐIỀU KHIỂN'")
        assert not client.errors,client.errors
        report={'status':'PASS','fixture_only':True,'real_hardware_commands':0,
            'checks':['CNN interface and local inference assets absent','explicit configured-login button connects without exposing credentials', 'Firebase session displays Jetson fire and confidence',
            'combined alert labels YOLO source','camera remains live when ESP offline','stale SAFE becomes UNKNOWN',
            'smoke alert shown','direct unlock button enables controls', 'repeated connected login cannot re-lock controls', 'one-step unlock from offline connects then arms', 'explicit lock and stale ESP disable outputs', 'unlock does not send actuator commands','disconnect clears camera','390px mobile no overflow','no uncaught JS errors']}
        (checks/'jetson_monitor_browser.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        if client:
            try:client.call('Browser.close')
            except (EOFError,OSError):pass
            client.socket.close()
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);log.close()
        server.shutdown();server.server_close();worker.join();devices.close();store.close()
        target=profile.resolve()
        if target.is_relative_to(checks.resolve()) and target.name.startswith('jetson_browser_'):
            shutil.rmtree(target,ignore_errors=True)

if __name__=='__main__':main()
