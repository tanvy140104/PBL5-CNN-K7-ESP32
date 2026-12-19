"""Read-only review of user-selected local videos via Chrome decoding and the real model."""
import base64,io,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
from PIL import Image,ImageDraw
from check_browser import CDP,wait_for
ROOT=Path(__file__).resolve().parents[1]

def main():
    checks=ROOT/'integration/checks';output=checks/'user_video_review_optimized';output.mkdir(exist_ok=True)
    profile=Path(tempfile.mkdtemp(prefix='video_review_',dir=checks));client=None
    log=(output/'chrome.log').open('w',encoding='utf-8')
    process=subprocess.Popen(['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=subprocess.DEVNULL,stderr=log)
    try:
        deadline=time.monotonic()+20
        while not (profile/'DevToolsActivePort').exists():
            if time.monotonic()>deadline:raise TimeoutError('Chrome startup')
            time.sleep(.2)
        port=(profile/'DevToolsActivePort').read_text().splitlines()[0]
        pages=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json'))
        client=CDP(next(x['webSocketDebuggerUrl'] for x in pages if x['type']=='page'))
        client.call('Runtime.enable');client.call('Page.navigate',{'url':'http://127.0.0.1:8765/'})
        wait_for(client,"document.getElementById('aiStatus')?.textContent.includes('sẵn sàng')")
        client.evaluate("const input=document.createElement('input');input.type='file';input.id='reviewInput';document.body.append(input);window.reviewVideo=document.createElement('video');reviewVideo.muted=true;reviewVideo.preload='auto';document.body.append(reviewVideo)")
        doc=client.call('DOM.getDocument');node=client.call('DOM.querySelector',{'nodeId':doc['root']['nodeId'],'selector':'#reviewInput'})['nodeId']
        reports=[];tiles=[]
        files=sorted(Path(r'D:\CNN\TAI_LIEU_BAO_CAO\video').glob('*.mp4'))
        for index,path in enumerate(files,1):
            client.call('DOM.setFileInputFiles',{'nodeId':node,'files':[str(path)]})
            metadata=client.evaluate("(async()=>{if(reviewVideo.src)URL.revokeObjectURL(reviewVideo.src);const ready=new Promise((resolve,reject)=>{reviewVideo.onloadeddata=resolve;reviewVideo.onerror=reject});reviewVideo.src=URL.createObjectURL(document.getElementById('reviewInput').files[0]);await ready;return {duration:reviewVideo.duration,width:reviewVideo.videoWidth,height:reviewVideo.videoHeight}})()")
            record={'file':str(path),'metadata':metadata,'frames':[]}
            for j,fraction in enumerate((.15,.5,.85),1):
                target=metadata['duration']*fraction
                result=client.evaluate("""(async()=>{
                  const t=TARGET;await new Promise(resolve=>{reviewVideo.onseeked=resolve;reviewVideo.currentTime=t});
                  const canvas=document.createElement('canvas');const scale=Math.min(1,960/Math.max(reviewVideo.videoWidth,reviewVideo.videoHeight));
                  canvas.width=Math.round(reviewVideo.videoWidth*scale);canvas.height=Math.round(reviewVideo.videoHeight*scale);canvas.getContext('2d').drawImage(reviewVideo,0,0,canvas.width,canvas.height);
                  const raw=canvas.toDataURL('image/jpeg',.86);const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.86));const start=performance.now();
                  const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'image/jpeg','X-AI-Source':'video'},body:blob});const result=await response.json();if(!response.ok)throw new Error(result.error);
                  return {raw:raw.split(',')[1],time:reviewVideo.currentTime,http_ms:Math.round(performance.now()-start),result};
                })()""".replace('TARGET',repr(target)))
                payload=result['result'];raw=result.pop('raw');annotated=payload.pop('image_base64')
                raw_path=output/f'video{index}_frame{j}_raw.jpg';raw_path.write_bytes(base64.b64decode(raw))
                annotated_path=output/f'video{index}_frame{j}_prediction.jpg';annotated_path.write_bytes(base64.b64decode(annotated))
                record['frames'].append(result)
                tile=Image.new('RGB',(480,305),'#0f172a');im=Image.open(annotated_path);im.thumbnail((480,270));tile.paste(im,((480-im.width)//2,25+(270-im.height)//2));ImageDraw.Draw(tile).text((8,7),f'Video {index} | {target:.2f}s | '+','.join(d['name'] for d in payload['detections']),fill='white');tiles.append(tile)
            reports.append(record)
        sheet=Image.new('RGB',(1440,305*len(files)),'#0f172a')
        for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*480,(i//3)*305))
        sheet.save(output/'contact_sheet.jpg',quality=92)
        report={'purpose':'Three sampled frames per user video; no ground-truth boxes, not an accuracy benchmark','physical_camera_used':False,'real_actuator_commands_sent':0,'videos':reports}
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps([{'file':Path(r['file']).name,'metadata':r['metadata'],'samples':[{'time':f['time'],'http_ms':f['http_ms'],'classes':[d['name'] for d in f['result']['detections']]} for f in r['frames']]} for r in reports],ensure_ascii=False,indent=2))
    finally:
        if client:
            try:client.call('Browser.close')
            except (EOFError,OSError,RuntimeError):pass
            client.socket.close()
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);log.close()
        if profile.resolve().is_relative_to(checks.resolve()) and profile.name.startswith('video_review_'):shutil.rmtree(profile,ignore_errors=True)
if __name__=='__main__':main()
