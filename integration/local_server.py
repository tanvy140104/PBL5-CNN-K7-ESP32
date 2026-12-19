"""Serve the ESP32 controls and read-only Jetson camera dashboard on loopback."""
import argparse
import base64
import io
import json
import math
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie
from pathlib import Path

from device_service import DeviceError, DeviceService, EventStore, load_firebase_config
from cnn_alarm import NEAR_AREA_RATIO, CONFIRM_FRAMES, ALARM_TTL_MS

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
WEB = ROOT / 'pbl5lan2/Fire_Alarm_Restore_v2/Fire_Alarm_Restore_v2/index_fire_alarm_v2.html'
MAX_UPLOAD = 8 * 1024 * 1024


def alarm_mode(detections):
    names = {item['name'] for item in detections}
    return 'ALARM' if 'fire' in names else 'WARNING' if 'smoke' in names else 'NO_DETECTION'


def local_dashboard(local_cnn=False):
    page=(HERE/'dashboard.html').read_text(encoding='utf-8')
    scripts='<script src="/device.js" defer></script>'
    if local_cnn:
        scripts+='<script src="/smoke_confirmation.js" defer></script><script src="/local_ai.js" defer></script>'
    sections={'CONNECTION':(HERE/'device_panel.html').read_text(encoding='utf-8'),
              'LOCAL_AI':(HERE/'local_panel.html').read_text(encoding='utf-8') if local_cnn else '',
              'JETSON':(HERE/'jetson_panel.html').read_text(encoding='utf-8'),
              'HISTORY':(HERE/'history_panel.html').read_text(encoding='utf-8'),'SCRIPTS':scripts}
    for key,value in sections.items():page=page.replace('{{'+key+'}}',value)
    return page.encode('utf-8')


class Detector:
    def __init__(self, device, threshold, smoke_threshold=None):
        sys.path.insert(0, str(ROOT / 'CNN/src'))
        import torch
        from common import load_detector, select_device
        from predict import resolve_checkpoint
        from calibration import checkpoint_sha256, load_thresholds

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = select_device(device)
        from model_selection import resolve_active_model
        try:active=resolve_active_model(ROOT)
        except (ValueError,KeyError,OSError) as error:
            print('Active candidate rejected; loading the HF-014 baseline: '+type(error).__name__,flush=True)
            active=None
        if active:
            sys.path.insert(0,str(ROOT/'CNN/improvement'))
            from k7_fpn import build_model,ARCHITECTURE
            checkpoint=active['checkpoint'];metadata=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if metadata.get('architecture')!=ARCHITECTURE or metadata['config'].get('pretrained') is not False:
                raise ValueError('Unexpected K7 candidate architecture')
            self.model=build_model(metadata['config']);self.model.load_state_dict(metadata['model_state_dict']);self.model.to(self.device)
            run_id=active['run_id'];architecture='CustomCNN K7 + Context FPN + Faster R-CNN'
            expected_sha=active['checkpoint_sha256'];calibration_path=active['calibration']
        else:
            checkpoint,provenance=resolve_checkpoint()
            if provenance.get('run_id')!='HF-014':raise ValueError('Unexpected baseline registry model')
            self.model,metadata=load_detector(checkpoint,self.device)
            if metadata['config']['smoke_test']:raise ValueError('A trained baseline checkpoint is required')
            run_id='HF-014';architecture='CNN K7 + Faster R-CNN'
            expected_sha=provenance['registry_checkpoint_sha256'];calibration_path=checkpoint.parent/'calibration.json'
        if checkpoint_sha256(checkpoint)!=expected_sha:raise ValueError('Checkpoint changed while loading')
        self.model.eval();calibrated=load_thresholds(calibration_path,checkpoint)
        from k7_inference import fuse_backbone_batchnorm,load_runtime_profile
        self.fused_blocks=fuse_backbone_batchnorm(self.model)
        try:self.inference_profile=load_runtime_profile(ROOT,expected_sha)
        except (ValueError,KeyError,OSError) as error:
            print('K7 inference profile rejected: '+type(error).__name__,flush=True);self.inference_profile=None
        if self.inference_profile:
            calibrated={1:self.inference_profile['thresholds']['fire'],2:self.inference_profile['thresholds']['smoke']}
        fire=threshold if threshold is not None else calibrated[1] if active else .5
        self.thresholds={1:fire,2:calibrated[2] if smoke_threshold is None else smoke_threshold};self.threshold=fire
        self.smoke_override=smoke_threshold is not None
        self.info={'run_id':run_id,'architecture':architecture,'device':str(self.device),'threshold':fire,
                   'thresholds':{'fire':self.thresholds[1],'smoke':self.thresholds[2]},
                   'smoke_threshold_source':'full-validation calibration' if smoke_threshold is None else 'CLI override',
                   'smoke_confirmation':{'frames':3,'max_gap_ms':5000,'min_iou':.2,'evaluation':'heuristic; not measured on real webcam'},
                   'checkpoint_sha256':expected_sha,'pretrained':False,'author':'Tấn Vỹ',
                   'fused_batchnorm_blocks':self.fused_blocks,'inference_profile':self.inference_profile['name'] if self.inference_profile else 'K7_FUSED_STANDARD',
                   'sensitivity_modes':['balanced','sensitive'] if self.inference_profile else ['balanced'],
                   'threshold_source':'full-validation inference calibration' if self.inference_profile else 'checkpoint validation calibration'}
        # Initialize CUDA kernels before READY, not on the user's first video frame.
        if self.device.type=='cuda':
            began=time.perf_counter()
            with torch.inference_mode():
                for height,width in ((480,640),(540,960)):
                    self.model([torch.zeros((3,height,width),device=self.device)])
            torch.cuda.synchronize(self.device)
            self.info['startup_warmup_ms']=round((time.perf_counter()-began)*1000)
            self.info['inference_warmed_up']=True

    def infer(self, data, sensitivity="balanced"):
        if sensitivity not in ('balanced','sensitive'):raise ValueError('Invalid sensitivity mode')
        if sensitivity=='sensitive' and not self.inference_profile:raise ValueError('Cấu hình nhạy khói chưa sẵn sàng.')
        thresholds=dict(self.thresholds)
        if sensitivity=='sensitive' and not self.smoke_override:thresholds[2]=self.inference_profile['sensitive_thresholds']['smoke']
        model_info={**self.info,'sensitivity':sensitivity,'thresholds':{'fire':thresholds[1],'smoke':thresholds[2]}}
        from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
        from torchvision.transforms.functional import pil_to_tensor

        try:
            with Image.open(io.BytesIO(data)) as source:
                if source.width * source.height > 16_000_000:
                    raise ValueError('Ảnh quá lớn; tối đa 16 triệu pixel.')
                image = ImageOps.exif_transpose(source).convert('RGB')
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError('Không đọc được ảnh. Hãy chọn ảnh JPEG/PNG hợp lệ.') from exc
        image.thumbnail((1280, 1280))
        started = time.perf_counter()
        with self.torch.inference_mode():
            prediction = self.model([pil_to_tensor(image).float().div(255).to(self.device)])[0]
        from detection_policy import select_detections
        records = select_detections(prediction['boxes'].cpu().tolist(),prediction['scores'].cpu().tolist(),
                                    prediction['labels'].cpu().tolist(),thresholds)
        draw = ImageDraw.Draw(image)
        for detection in records:
            box,score,name=detection['box_xyxy'],detection['score'],detection['name']
            color = '#ff3456' if name=='fire' else '#38bdf8'
            draw.rectangle(box, outline=color, width=3)
            draw.text((max(0, box[0]), max(0, box[1] - 14)), f'{name} {score:.2f}',
                      fill=color, stroke_width=1, stroke_fill='white')
        result = io.BytesIO()
        image.save(result, format='JPEG', quality=85)
        return {'schema_version': 1, 'model': model_info, 'mode': alarm_mode(records),
                'detections': records, 'width': image.width, 'height': image.height,
                'box_format': 'xyxy pixels', 'processing_ms': round((time.perf_counter() - started) * 1000),
                'processed_at_unix_ms': round(time.time() * 1000),
                'image_base64': base64.b64encode(result.getvalue()).decode('ascii')}


def make_server(port, detector=None, devices=None, configured_login=None):
    from configured_connection import load_configured_login
    configured_login = configured_login or (lambda: load_configured_login(WEB))
    inference_lock = threading.Lock()
    devices = devices or DeviceService(EventStore(':memory:'), load_firebase_config(WEB), start_worker=False)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True

        def handle_one_request(self):
            # A persistent socket can carry a different cookie on its next request.
            self.__dict__.pop('_session_key',None)
            self.__dict__.pop('_new_session',None)
            return super().handle_one_request()
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def session_key(self):
            if not hasattr(self, '_session_key'):
                cookie = SimpleCookie()
                try:
                    cookie.load(self.headers.get('Cookie', ''))
                except Exception:
                    pass
                value = cookie.get('pbl5_session')
                candidate = value.value if value else ''
                with devices.lock:
                    self._new_session = candidate not in devices.sessions
                self._session_key = secrets.token_hex(24) if self._new_session else candidate
                devices.session(self._session_key)
            return self._session_key

        def send_data(self, status, data, mime='application/json; charset=utf-8'):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            session_key = self.session_key()
            if self._new_session:
                self.send_header('Set-Cookie', f'pbl5_session={session_key}; HttpOnly; SameSite=Strict; Path=/')
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            if status >= 400:
                self.close_connection = True
                self.send_header('Connection','close')
            self.send_header('Cache-Control', 'no-store')
            if mime.startswith('text/csv'):
                self.send_header('Content-Disposition', 'attachment; filename="pbl5_history.csv"')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def valid_host(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',
                                               f'localhost:{self.server.server_port}'}

        def do_GET(self):
            if not self.valid_host():
                self.send_data(403, {'error': 'Local host only'})
            elif self.path in ('/', '/index_fire_alarm_v2.html'):
                self.send_data(200, local_dashboard(detector is not None), 'text/html; charset=utf-8')
            elif self.path == '/dashboard.css':
                self.send_data(200,(HERE/'dashboard.css').read_bytes(),'text/css; charset=utf-8')
            elif self.path == '/device.js' or (self.path in ('/local_ai.js','/smoke_confirmation.js') and detector is not None):
                self.send_data(200, (HERE / self.path[1:]).read_bytes(), 'text/javascript; charset=utf-8')
            elif self.path == '/api/health':
                device = devices.state(self.session_key())
                self.send_data(200, {'status': 'READY', 'app': 'esp-jetson', 'model': detector.info if detector else {},
                                     'local_inference_available': detector is not None,
                                     'hardware_connected': device['connection'] == 'firebase' and device['online'],
                                     'device_online': device['online'],
                                     'cnn_esp_bridge': {'version': 1, 'near_area_ratio': NEAR_AREA_RATIO,
                                                        'live_confirm_frames': CONFIRM_FRAMES, 'ttl_ms': ALARM_TTL_MS},
                                     'integration_version': 2})
            elif self.path == '/api/device':
                self.send_data(200, devices.state(self.session_key()))
            elif self.path == '/api/history':
                self.send_data(200, {'events': devices.store.rows()})
            elif self.path == '/api/history.csv':
                self.send_data(200, devices.store.csv_bytes(), 'text/csv; charset=utf-8')
            else:
                self.send_data(404, {'error': 'Not found'})

        def do_POST(self):
            origin = self.headers.get('Origin')
            if not self.valid_host() or (origin and origin != 'http://' + self.headers.get('Host', '')):
                self.send_data(403, {'error': 'Local origin only'})
                return
            if self.path in ('/api/cnn/stop', '/api/device/connect', '/api/device/connect-configured', '/api/device/arm', '/api/device/scenario', '/api/device/command'):
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 16384 or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                        raise DeviceError('Yêu cầu JSON không hợp lệ.')
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise DeviceError('Yêu cầu phải là JSON object.')
                    key = self.session_key()
                    if self.path == '/api/cnn/stop':
                        state = devices.cnn_alarm.stop(key, payload.get('stream'))
                    elif self.path.endswith('/connect-configured'):
                        state = devices.connect(key, configured_login())
                    elif self.path.endswith('/connect'):
                        state = devices.connect(key, payload)
                    elif self.path.endswith('/arm'):
                        state = devices.arm(key, payload.get('enabled'))
                    elif self.path.endswith('/scenario'):
                        state = devices.scenario(key, payload.get('name'))
                    else:
                        state = devices.command(key, payload)
                    self.send_data(200, state)
                except (DeviceError, ValueError, json.JSONDecodeError) as exc:
                    self.send_data(400, {'error': str(exc)})
                except Exception:
                    self.send_data(500, {'error': 'Không xử lý được kết nối thiết bị.'})
                return
            if self.path != '/api/predict':
                self.send_data(404, {'error': 'Not found'})
                return
            if detector is None:
                self.send_data(503, {'error': 'Web này chỉ dùng cho điều khiển ESP và giám sát Jetson.'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_UPLOAD:
                self.send_data(413, {'error': 'Ảnh phải có dung lượng từ 1 byte đến 8 MB.'})
                return
            if self.headers.get('Content-Type', '').split(';')[0] not in ('image/jpeg', 'image/png', 'image/webp'):
                self.send_data(415, {'error': 'Chỉ nhận ảnh JPEG/PNG/WebP.'})
                return
            if not inference_lock.acquire(blocking=False):
                self.send_data(429, {'error': 'AI đang xử lý ảnh khác. Hãy thử lại sau.'})
                return
            try:
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError('Dữ liệu ảnh chưa đầy đủ.')
                sensitivity=self.headers.get('X-AI-Sensitivity','balanced')
                if sensitivity not in ('balanced','sensitive'):raise ValueError('Invalid sensitivity mode')
                source = self.headers.get('X-AI-Source', 'image')
                if source not in ('image', 'video', 'webcam'):
                    source = 'image'
                ticket = devices.cnn_alarm.begin(self.session_key(), self.headers.get('X-AI-Stream', 'legacy'))
                if ticket is None:
                    self.send_data(409, {'error': 'Nguồn CNN đã dừng. Hãy mở nguồn ảnh mới.'})
                    return
                result = detector.infer(data,sensitivity='sensitive') if sensitivity=='sensitive' else detector.infer(data)
                result['hardware_alarm'] = devices.cnn_alarm.submit(ticket, result, source)
                devices.store.add('ai', 'detection', result['mode'],
                                  {key: value for key, value in result.items() if key != 'image_base64'} | {'input_source': source})
                self.send_data(200, result)
            except ValueError as exc:
                self.send_data(400, {'error': str(exc)})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception:
                self.send_data(500, {'error': 'AI xử lý thất bại. Dừng nguồn ảnh và thử lại.'})
            finally:
                inference_lock.release()

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--threshold', type=float, help='Override fire confidence threshold')
    parser.add_argument('--smoke-threshold',type=float,help='Override the smoke threshold selected on validation')
    parser.add_argument('--monitor-only', action='store_true', help='Only ESP/Jetson monitoring, without loading local CNN')
    args = parser.parse_args()
    if args.threshold is not None and (not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1):
        parser.error('--threshold must be in [0, 1]')
    if args.smoke_threshold is not None and (not math.isfinite(args.smoke_threshold) or not 0<=args.smoke_threshold<=1):
        parser.error('--smoke-threshold must be in [0, 1]')
    if not args.monitor_only:
        print('Đang nạp CustomCNN K7 của Tấn Vỹ...', flush=True)
    detector = None if args.monitor_only else Detector(args.device, args.threshold, args.smoke_threshold)
    data_dir = HERE / 'data'
    data_dir.mkdir(exist_ok=True)
    store = EventStore(data_dir / 'history.sqlite3')
    devices = DeviceService(store, load_firebase_config(WEB))
    server = make_server(args.port, detector, devices)
    print(f'Web cục bộ: http://127.0.0.1:{server.server_port} | Thiết bị AI: {detector.device if detector else 'Jetson qua Firebase'}', flush=True)
    print('Bấm Kết nối bằng cấu hình ESP có sẵn trên web để nhận dữ liệu. Ctrl+C để dừng.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        devices.close()
        store.close()


if __name__ == '__main__':
    main()
