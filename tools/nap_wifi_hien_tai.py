"""Upload existing firmware with saved Wi-Fi. Never print configuration values."""
from pathlib import Path
import datetime,hashlib,json,os,re,subprocess,sys
import serial.tools.list_ports

ROOT=Path(__file__).resolve().parents[1]
HW=ROOT/'pbl5lan2/Fire_Alarm_Restore_v2/Fire_Alarm_Restore_v2'
CHECKS=ROOT/'integration/checks'
assert ROOT==Path(r'D:\PBL5_TICH_HOP_MOI')
main=HW/'src/main.cpp';config=HW/'include/secrets.h'
source=main.read_bytes();source_sha=hashlib.sha256(source).hexdigest()
assert re.search(rb'#define\s+MQ2_THRESHOLD\s+3000\b',source)
ports=[p for p in serial.tools.list_ports.comports() if p.device=='COM3' and p.vid==6790]
assert len(ports)==1,'Expected ESP USB device on COM3'
assert config.is_file()
env=dict(os.environ,PLATFORMIO_CORE_DIR=r'C:\Users\DELL\.platformio',PYTHONUTF8='1')
print('Building and uploading saved ESP configuration on COM3; no private values will be printed.',flush=True)
result=subprocess.run([r'C:\Users\DELL\.platformio\penv\Scripts\platformio.exe','run','-e','esp32dev','-t','upload','--upload-port','COM3'],
 cwd=HW,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
raw=result.stdout+'\n'+result.stderr
safe=[]
for line in raw.splitlines():
 text=line.strip()
 if re.match(r'^(?:Processing esp32dev|Serial port COM3|Chip is ESP32|Connecting|Writing at |Wrote \d+|Hash of data verified|Hard resetting|=+.*(?:SUCCESS|FAILED))',text):safe.append(text)
locations=sorted(set(re.findall(r'((?:secrets\.h|main\.cpp):\d+(?::\d+)?)',raw))) if result.returncode else []
assert hashlib.sha256(main.read_bytes()).hexdigest()==source_sha
binary=HW/'.pio/build/esp32dev/firmware.bin'
record={'at':datetime.datetime.now().astimezone().isoformat(),'port':'COM3','MQ2_threshold':3000,
 'firmware_source_sha256':source_sha,'saved_config_modified_at':datetime.datetime.fromtimestamp(config.stat().st_mtime).astimezone().isoformat(),
 'private_config_values_printed':False,'upload_exit_code':result.returncode,'uploaded':result.returncode==0,
 'private_config_error_locations':locations,'sanitized_log':'integration/checks/wifi_cnn_restore_upload.txt',
 'firmware_binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest() if binary.is_file() else None}
(CHECKS/'wifi_cnn_restore_upload.txt').write_text('\n'.join(safe),encoding='utf-8')
(CHECKS/'wifi_cnn_restore_upload.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n'.join(safe[-12:]),flush=True)
print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
sys.exit(result.returncode)
