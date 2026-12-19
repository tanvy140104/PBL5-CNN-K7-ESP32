"""Real active-model inference; isolated ESP simulation and synthetic camera/video only."""
import base64,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
from check_browser import CDP,wait_for

ROOT=Path(__file__).resolve().parents[1]


def main():
    health=json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=10))
    expected=json.loads((ROOT/'integration/active_model.json').read_text(encoding='utf-8'))
    assert health['model']['run_id']==expected['run_id'],health['model']
    assert health['model']['checkpoint_sha256']==expected['checkpoint_sha256']
    checks=ROOT/'integration/checks'
    profile=Path(tempfile.mkdtemp(prefix='cnn_browser_',dir=checks))
    log=(checks/'cnn_browser_chrome.log').open('w',encoding='utf-8')
    process=subprocess.Popen(['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless=new',
        '--no-first-run','--no-default-browser-check','--disable-background-networking','--remote-debugging-port=0',
        '--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',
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
        client.call('Runtime.enable');client.call('Network.enable')
        client.call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        client.call('Page.navigate',{'url':'http://127.0.0.1:8765/'})
        wait_for(client,"document.getElementById('aiStatus')?.textContent.includes('sẵn sàng')")
        assert client.evaluate("!document.getElementById('aiWebcam').disabled && !!document.getElementById('jetsonPanel')")
        client.evaluate("""window.testPostPaths=[];window.cnnRequestTimings=[];window.cnnActiveRequests=0;window.cnnPeakRequests=0;const checkedFetch=window.fetch;
          window.fetch=function(path,options){
            if(options?.method==='POST')window.testPostPaths.push(path);
            if(path==='/api/device/command')throw new Error('This browser check never sends actuator commands');
            if(path==='/api/predict'){
              const item={start:performance.now(),completed:false};window.cnnRequestTimings.push(item);
              window.cnnActiveRequests++;window.cnnPeakRequests=Math.max(window.cnnPeakRequests,window.cnnActiveRequests);
              return checkedFetch.apply(this,arguments).then(response=>{item.completed=true;item.http_ms=performance.now()-item.start;return response;}).finally(()=>window.cnnActiveRequests--);
            }
            return checkedFetch.apply(this,arguments);
          };""")
        policy_checks=client.evaluate("""(()=>{
          const smoke=[{name:'smoke',score:.9,box_xyxy:[0,0,100,100]}];
          const other=[{name:'smoke',score:.9,box_xyxy:[300,300,400,400]}];
          const gate=new CNNSmokeConfirmation();
          const one=gate.update(smoke,1000),two=gate.update(smoke,1600),three=gate.update(smoke,2200);
          gate.update([],2800);const reset=gate.update(smoke,3400);
          const distant=gate.update(other,4000);const gap=gate.update(other,10000);
          return {one,two,three,reset,distant,gap};
        })()""")
        assert not policy_checks['one']['confirmed'] and not policy_checks['two']['confirmed']
        assert policy_checks['three']['confirmed']
        assert all(policy_checks[key]['streak']==1 for key in ('reset','distant','gap'))
        # Explicit simulation in a separate browser profile: cannot actuate real ESP.
        client.evaluate("document.getElementById('espSource').value='mock';document.getElementById('espSource').dispatchEvent(new Event('change'));document.getElementById('espConnectForm').requestSubmit()")
        wait_for(client,"document.getElementById('espMode').textContent === 'ESP: SAFE' && !document.getElementById('buzzerOnBtn').disabled")
        document=client.call('DOM.getDocument')
        node=client.call('DOM.querySelector',{'nodeId':document['root']['nodeId'],'selector':'#aiFile'})['nodeId']
        image=ROOT/'CNN/HomeFire/test/images/test_10.jpg'
        client.call('DOM.setFileInputFiles',{'nodeId':node,'files':[str(image)]})
        wait_for(client,"document.getElementById('aiStatus').textContent.startsWith('Đã phân tích ảnh tĩnh')",timeout=60)
        assert client.evaluate("document.getElementById('aiResult').naturalWidth>0 && !document.getElementById('aiDownload').classList.contains('hidden')")
        assert client.evaluate("document.getElementById('espMode').textContent === 'ESP: SAFE'")
        image_report=client.evaluate("({mode:document.getElementById('aiMode').textContent,timing:document.getElementById('aiTiming').textContent,detections:[...document.querySelectorAll('#aiDetections li')].map(x=>x.textContent)})")
        assert client.evaluate("!document.getElementById('aiSensitivity').disabled")
        client.evaluate("document.getElementById('aiSensitivity').value='sensitive';document.getElementById('aiSensitivity').dispatchEvent(new Event('change'))")
        wait_for(client,"document.getElementById('aiTiming').textContent.includes('khói 0.84')")
        client.evaluate("document.getElementById('aiSensitivity').value='balanced';document.getElementById('aiSensitivity').dispatchEvent(new Event('change'))")
        wait_for(client,"document.getElementById('aiTiming').textContent.includes('khói 0.88')")
        screenshot=client.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True})
        (checks/'cnn_restored_browser.png').write_bytes(base64.b64decode(screenshot['data']))
        client.evaluate("document.getElementById('aiStop').click()")
        assert client.evaluate("document.getElementById('aiMode').textContent === 'CHƯA CÓ NGUỒN ẢNH'")
        assert client.evaluate("document.getElementById('aiTiming').textContent.includes('Kết quả cũ')")
        # Browser fake camera, not the user's physical webcam.
        client.evaluate("document.getElementById('aiWebcam').click()")
        wait_for(client,"document.getElementById('aiStatus').textContent.startsWith('Đang nhận diện webcam')",timeout=60)
        client.evaluate("window.cadenceIndex=window.cnnRequestTimings.length;new Promise(resolve=>setTimeout(resolve,4500))")
        cadence=client.evaluate("({samples:window.cnnRequestTimings.slice(window.cadenceIndex).filter(r=>r.completed),max_concurrent:window.cnnPeakRequests})")
        assert cadence['max_concurrent']==1,cadence
        assert len(cadence['samples'])>=3,cadence
        assert client.evaluate("document.getElementById('aiTiming').textContent.includes('Trễ nguồn')")
        client.evaluate("window.testCameraStream=document.getElementById('aiVideo').srcObject;document.getElementById('aiStop').click()")
        assert client.evaluate("document.getElementById('aiVideo').srcObject===null && window.testCameraStream.getTracks().every(x=>x.readyState==='ended')")
        # Controlled smoke outputs test the actual webcam UI confirmation flow, not model accuracy.
        client.evaluate("""window.beforeSmokeFixture=window.fetch;window.respondSmoke=null;
          const smokeFrame={mode:'WARNING',detections:[{name:'smoke',score:.9,box_xyxy:[10,10,100,100]}],
            image_base64:document.getElementById('aiResult').src.split(',')[1],
            model:{run_id:'TEST_SMOKE_GATE_ONLY',thresholds:{fire:.5,smoke:.8}},processing_ms:1,width:640,height:480};
          window.fetch=function(path,options){
            if(path==='/api/predict')return new Promise(resolve=>{window.respondSmoke=()=>resolve(new Response(JSON.stringify(smokeFrame),{status:200,headers:{'Content-Type':'application/json'}}));});
            return window.beforeSmokeFixture.apply(this,arguments);
          };
          document.getElementById('aiWebcam').click();""")
        for streak in (1,2,3):
            wait_for(client,"typeof window.respondSmoke==='function'")
            client.evaluate('window.respondSmoke();window.respondSmoke=null')
            if streak<3:
                wait_for(client,f"document.getElementById('aiMode').textContent.includes('{streak}/3 KHUNG')")
                assert not client.evaluate("document.getElementById('systemMode').textContent.includes('PHÁT HIỆN KHÓI')")
            else:
                wait_for(client,"document.getElementById('aiMode').textContent.includes('PHÁT HIỆN KHÓI')")
                assert client.evaluate("document.getElementById('systemMode').textContent.includes('CNN K7') && document.getElementById('systemMode').textContent.includes('PHÁT HIỆN KHÓI')")
        assert client.evaluate("document.getElementById('aiSaveExample').href.startsWith('blob:') && document.getElementById('aiSaveExample').download.endsWith('.jpg')")
        client.evaluate("document.getElementById('aiVideo').pause()")
        assert not client.evaluate("document.getElementById('systemMode').textContent.includes('PHÁT HIỆN KHÓI')")
        client.evaluate("document.getElementById('aiStop').click();window.fetch=window.beforeSmokeFixture")
        # Generate a video file locally, exercise upload picker, decode, inference, pause, seek and end.
        client.evaluate("""(async()=>{
          const canvas=document.createElement('canvas');canvas.width=320;canvas.height=240;
          const context=canvas.getContext('2d');context.fillStyle='#555';context.fillRect(0,0,320,240);
          const stream=canvas.captureStream(5);const recorder=new MediaRecorder(stream,{mimeType:'video/webm'});
          const chunks=[];recorder.ondataavailable=e=>chunks.push(e.data);
          const done=new Promise(resolve=>recorder.onstop=resolve);
          const draw=setInterval(()=>{context.fillStyle='#555';context.fillRect(0,0,320,240);context.fillStyle='#888';context.fillRect((Date.now()/10)%280,40,30,30);},100);
          recorder.start();await new Promise(resolve=>setTimeout(resolve,2500));clearInterval(draw);recorder.stop();await done;stream.getTracks().forEach(t=>t.stop());
          const transfer=new DataTransfer();transfer.items.add(new File(chunks,'synthetic-test.webm',{type:'video/webm'}));
          document.getElementById('aiVideo').loop=true;
          const input=document.getElementById('aiFile');input.files=transfer.files;input.dispatchEvent(new Event('change',{bubbles:true}));
        })()""")
        wait_for(client,"document.getElementById('aiStatus').textContent.startsWith('Đang nhận diện video')",timeout=60)
        client.evaluate("document.getElementById('aiVideo').pause()")
        assert client.evaluate("document.getElementById('aiMode').textContent.includes('TẠM DỪNG')")
        client.evaluate("document.getElementById('aiVideo').currentTime=0.3")
        client.evaluate("document.getElementById('aiVideo').play()")
        wait_for(client,"document.getElementById('aiStatus').textContent.startsWith('Đang nhận diện video')",timeout=60)
        client.evaluate("const v=document.getElementById('aiVideo');v.loop=false;v.currentTime=Math.max(0,v.duration-0.1);void v.play()")
        wait_for(client,"document.getElementById('aiMode').textContent==='VIDEO ĐÃ KẾT THÚC'",timeout=15)
        client.evaluate("document.getElementById('aiStop').click()")
        # A delayed response which ignores abort must not restore a stopped source's alert.
        client.evaluate("""window.originalFetch=window.fetch;window.testInferencePending=false;
          window.fetch=function(path,options){
            if(path==='/api/predict'){
              window.testInferencePending=true;
              const payload={mode:'ALARM',detections:[{name:'fire',score:.9}],image_base64:document.getElementById('aiResult').src.split(',')[1],model:{run_id:'TEST_CANCEL_ONLY'},processing_ms:1,width:320,height:240};
              return new Promise(resolve=>setTimeout(()=>resolve(new Response(JSON.stringify(payload),{status:200,headers:{'Content-Type':'application/json'}})),900));
            } return window.originalFetch.apply(this,arguments);
          };""")
        client.call('DOM.setFileInputFiles',{'nodeId':node,'files':[str(image)]})
        wait_for(client,'window.testInferencePending')
        client.evaluate("document.getElementById('aiStop').click()")
        client.evaluate("new Promise(resolve=>setTimeout(resolve,1300))")
        assert client.evaluate("document.getElementById('aiMode').textContent==='CHƯA CÓ NGUỒN ẢNH'")
        client.evaluate('window.fetch=window.originalFetch')
        client.call('Network.setBlockedURLs',{'urls':['*api/predict*']})
        client.call('DOM.setFileInputFiles',{'nodeId':node,'files':[str(image)]})
        wait_for(client,"document.getElementById('aiStatus').textContent.startsWith('Không xử lý được:')")
        assert client.evaluate("!document.getElementById('aiMode').textContent.includes('KHÔNG PHÁT HIỆN')")
        client.call('Network.setBlockedURLs',{'urls':[]})
        history=client.evaluate("(async()=>await(await fetch('/api/history')).json())()")
        sources={r['payload'].get('input_source') for r in history['events'] if r['source']=='ai'}
        assert {'image','webcam','video'}<=sources,sources
        assert '/api/device/command' not in client.evaluate('window.testPostPaths')
        client.call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        assert client.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
        assert not client.errors,client.errors
        report={'status':'PASS','checked_at_unix_ms':round(time.time()*1000),'image_result':image_report,'active_model':health['model'],
          'smoke_policy_checks':policy_checks,'webcam_cadence':cadence, 'physical_camera_used':False,'real_actuator_commands_sent':0,
          'checks':['real active-model image inference and drawn result','model identity and threshold displayed','sensitivity switch reanalyzes the same image and restores balanced threshold',
            'ESP simulation values retained','smoke spatial continuity and time gap reset','actual webcam UI waits for 3 smoke frames','pause removes confirmed smoke alert','original unannotated frame export link','synthetic webcam inference and tracks released on stop','sequential inference concurrency and measured cadence','capture-to-result latency and source lag displayed',
            'synthetic WebM video inference','pause, seek, resume and end invalidate stale frames',
            'delayed response cannot restore stopped alert','network failure stays UNKNOWN',
            'all three input sources recorded','390px layout has no overflow','no uncaught JS errors']}
        (checks/'cnn_restored_browser.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        if client:
            try:client.evaluate("document.getElementById('aiStop')?.click()");client.call('Browser.close')
            except (EOFError,OSError,RuntimeError):pass
            client.socket.close()
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);log.close()
        target=profile.resolve()
        if target.is_relative_to(checks.resolve()) and target.name.startswith('cnn_browser_'):
            shutil.rmtree(target,ignore_errors=True)

if __name__=='__main__':main()
