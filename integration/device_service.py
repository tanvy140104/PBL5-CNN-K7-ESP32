"""ESP/Firebase adapter, isolated simulator and local history. No network on startup."""
import csv
import io
import json
import math
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SENSOR_KEYS = ('mode', 'updatedAt', 'bootId', 'sequence', 'lastSeen', 'lastCmdId', 'lastCmdStatus',
               'flameDO', 'flameAO', 'mq2AO', 'tempC', 'humi', 'dhtOk', 'fire', 'gas',
               'tempHigh', 'humiLow', 'manualBtn', 'resetBtn', 'buzzer', 'rgb', 'pump', 'servoAngle',
               'integrationVersion', 'cnnAlarmSupported', 'cnnActive', 'cnnFire', 'cnnSmoke',
               'cnnNearFire', 'cnnFireAreaPermille', 'cnnEventId')
MODES = {'SAFE', 'WARNING', 'ALARM', 'MANUAL', 'RESET'}
FRESH_MS = 15000
COMMAND_TTL_MS = 10000


class DeviceError(ValueError):
    pass


def now_ms():
    return int(time.time() * 1000)


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class EventStore:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, timestamp_ms INTEGER NOT NULL, '
                        'source TEXT NOT NULL, category TEXT NOT NULL, mode TEXT NOT NULL, payload TEXT NOT NULL)')
        self.db.commit()

    def add(self, source, category, mode, payload):
        with self.lock:
            self.db.execute('INSERT INTO events(timestamp_ms,source,category,mode,payload) VALUES(?,?,?,?,?)',
                            (now_ms(), source, category, mode, json.dumps(payload, ensure_ascii=False, allow_nan=False)))
            self.db.commit()

    def rows(self, limit=100):
        with self.lock:
            rows = self.db.execute('SELECT id,timestamp_ms,source,category,mode,payload FROM events ORDER BY id DESC LIMIT ?',
                                   (limit,)).fetchall()
        return [dict(zip(('id', 'timestamp_ms', 'source', 'category', 'mode', 'payload'),
                         (*row[:5], json.loads(row[5])))) for row in rows]

    def csv_bytes(self):
        # Snapshot export; the SQLite file retains the complete collection.
        rows = self.rows(100000)
        output = io.StringIO(newline='')
        fields = ['id', 'timestamp_ms', 'source', 'category', 'mode', 'tempC', 'humi', 'mq2AO',
                  'flameDO', 'flameAO', 'fire', 'gas', 'pump', 'buzzer', 'servoAngle', 'payload_json']
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in reversed(rows):
            item = {key: row[key] for key in fields[:5]}
            item.update({key: row['payload'].get(key, '') for key in fields[5:-1]})
            item['payload_json'] = json.dumps(row['payload'], ensure_ascii=False)
            writer.writerow(item)
        return ('\ufeff' + output.getvalue()).encode('utf-8')

    def close(self):
        with self.lock:
            self.db.close()


def load_firebase_config(web_path):
    import re
    local=Path(web_path).parent/'firebase-config.local.json'
    if local.is_file():
        try:fields=json.loads(local.read_text(encoding='utf-8-sig'))
        except (OSError,ValueError):raise DeviceError('Không đọc được firebase-config.local.json.') from None
    else:
        text = Path(web_path).read_text(encoding='utf-8-sig')
        block = re.search(r'const firebaseConfig\s*=\s*\{(.*?)\};', text, re.S)
        if not block:
            raise DeviceError('Không tìm thấy cấu hình Firebase của web nhúng.')
        try:fields=json.loads('{'+block.group(1)+'}')
        except ValueError:fields = dict(re.findall(r'(\w+)\s*:\s*"([^"]*)"', block.group(1)))
    if not isinstance(fields,dict) or not isinstance(fields.get('apiKey'),str) or not isinstance(fields.get('databaseURL'),str):
        raise DeviceError('Cấu hình Firebase không hợp lệ.')
    url = urllib.parse.urlparse(fields.get('databaseURL', ''))
    if url.scheme != 'https' or not url.hostname or not url.hostname.endswith(('.firebasedatabase.app', '.firebaseio.com')):
        raise DeviceError('Cấu hình địa chỉ Firebase không hợp lệ.')
    if not fields.get('apiKey'):
        raise DeviceError('Cấu hình Firebase thiếu API key.')
    return {'apiKey': fields['apiKey'], 'databaseURL': fields['databaseURL'].rstrip('/')}


class FirebaseREST:
    def __init__(self, config, email, password):
        self.config = config
        self.token_lock = threading.RLock()
        auth = self.request('https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=' +
                            urllib.parse.quote(config['apiKey']), 'POST',
                            {'email': email, 'password': password, 'returnSecureToken': True})
        self.set_tokens(auth['idToken'], auth['refreshToken'], auth.get('expiresIn', 3600))

    @staticmethod
    def request(url, method='GET', payload=None, form=False):
        data = None if payload is None else (urllib.parse.urlencode(payload).encode() if form else
                                            json.dumps(payload, separators=(',', ':'), allow_nan=False).encode())
        request = urllib.request.Request(url, data=data, method=method,
                                         headers={'Content-Type': 'application/x-www-form-urlencoded' if form else 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=6) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            # Never expose URLs containing auth tokens, credentials or remote response bodies.
            messages = {400: 'Đăng nhập/cấu hình Firebase không hợp lệ.',
                        401: 'Phiên Firebase hết hạn hoặc chưa có quyền truy cập.',
                        403: 'Firebase Rules từ chối truy cập.'}
            raise DeviceError(messages.get(exc.code, f'Firebase trả lỗi HTTP {exc.code}.')) from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            raise DeviceError('Không kết nối được Firebase. Kiểm tra Internet và cấu hình.') from None

    def set_tokens(self, token, refresh, expiry):
        self.token, self.refresh = token, refresh
        self.expiry = time.monotonic() + int(expiry) - 60

    def ensure_token(self):
        with self.token_lock:
            if time.monotonic() >= self.expiry:
                result = self.request('https://securetoken.googleapis.com/v1/token?key=' +
                                      urllib.parse.quote(self.config['apiKey']), 'POST',
                                      {'grant_type': 'refresh_token', 'refresh_token': self.refresh}, form=True)
                self.set_tokens(result['id_token'], result['refresh_token'], result['expires_in'])

    def get_camera(self):
        self.ensure_token()
        return self.request(self.config['databaseURL'] + '/ai_camera/latest.json?auth=' + urllib.parse.quote(self.token))

    def get_sensor(self):
        self.ensure_token()
        return self.request(self.config['databaseURL'] + '/sensor_logs/latest.json?auth=' + urllib.parse.quote(self.token))

    def send_command(self, command):
        self.ensure_token()
        # Replace the command object so old pump/manual/reset flags never leak into a later command.
        self.request(self.config['databaseURL'] + '/commands.json?auth=' + urllib.parse.quote(self.token), 'PUT', command)

    def send_cnn_alarm(self, payload):
        self.ensure_token()
        return self.request(self.config['databaseURL'] + '/cnn_alarm/latest.json?auth=' +
                            urllib.parse.quote(self.token), 'PUT', payload)


class DeviceSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.kind = 'offline'
        self.client = None
        self.sensor = None
        self.error = ''
        self.camera, self.camera_error, self.camera_logged = None, '', None
        self.armed = False
        self.pending = None
        self.last_key = None
        self.seen_at = 0
        self.access = time.monotonic()
        self.scenario = 'normal'
        self.boot = ''
        self.started = 0
        self.seq = 0
        self.manual = False
        self.pump = False
        self.buzzer = False
        self.reset_until = 0

    def online(self):
        stamp = (self.sensor or {}).get('lastSeen')
        return (not self.error and finite(stamp) and -5000 <= now_ms() - stamp <= FRESH_MS and
                self.sensor.get('mode') in MODES)

    def ready(self):
        data = self.sensor or {}
        return (self.online() and data.get('integrationVersion') == 2 and
                isinstance(data.get('bootId'), str) and bool(data['bootId']) and finite(data.get('updatedAt')))

    def public(self):
        from camera_monitor import camera_public
        data = self.sensor or {}
        return {'jetson': camera_public(self.camera, self.camera_error),
                'connection': self.kind, 'online': self.online(), 'firmware_ready': self.ready(),
                'armed': self.armed, 'can_command': self.armed and self.ready(),
                'sensor': self.sensor, 'error': self.error, 'last_command': self.pending,
                'last_received_at': self.seen_at, 'scenario': self.scenario,
                'legacy_firmware': self.kind == 'firebase' and bool(data) and data.get('integrationVersion') != 2}


class DeviceService:
    def __init__(self, store, config, client_factory=FirebaseREST, start_worker=True):
        self.store, self.config, self.client_factory = store, config, client_factory
        self.sessions = {}
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.worker = None
        from camera_monitor import CameraMonitor
        self.camera_monitor = CameraMonitor(self)
        from cnn_alarm import CNNAlarmBridge
        self.cnn_alarm = CNNAlarmBridge(self, start_worker=start_worker)
        self.camera_worker = None
        if start_worker:
            self.worker = threading.Thread(target=self.run, daemon=True, name='device-poll')
            self.worker.start()
            self.camera_worker = threading.Thread(target=self.camera_monitor.run, daemon=True, name='jetson-poll')
            self.camera_worker.start()

    def session(self, key):
        with self.lock:
            if key not in self.sessions:
                self.sessions[key] = DeviceSession()
            session = self.sessions[key]
            session.access = time.monotonic()
            return session

    def connect(self, key, payload):
        kind = payload.get('mode')
        if kind not in ('offline', 'mock', 'firebase'):
            raise DeviceError('Nguồn ESP không hợp lệ.')
        self.cnn_alarm.disconnect(key)
        session = self.session(key)
        with session.lock:
            session.kind, session.client, session.sensor = 'offline', None, None
            session.camera, session.camera_error, session.camera_logged = None, '', None
            session.error, session.armed, session.pending, session.last_key = '', False, None, None
            if kind == 'firebase':
                email, password = payload.get('email'), payload.get('password')
                if not isinstance(email, str) or not isinstance(password, str) or not email.strip() or not password:
                    raise DeviceError('Nhập email và mật khẩu tài khoản Firebase của web.')
                session.client = self.client_factory(self.config, email.strip(), password)
            session.kind = kind
            session.started, session.boot, session.seq = now_ms(), 'sim-' + secrets.token_hex(6), 0
            session.scenario, session.manual, session.pump, session.buzzer = 'normal', False, False, False
            session.reset_until = 0
            # Simulation can be controlled immediately; real hardware requires the user's arm switch.
            session.armed = kind == 'mock'
            self.poll(session)
            return session.public()

    def mock_sensor(self, session):
        if session.scenario == 'offline':
            return None
        session.seq += 1
        fire, gas = session.scenario == 'fire', session.scenario == 'smoke'
        mode = ('RESET' if now_ms() < session.reset_until else 'MANUAL' if session.manual else
                'ALARM' if fire else 'WARNING' if gas else 'SAFE')
        return {'integrationVersion': 2, 'bootId': session.boot, 'sequence': session.seq,
                'lastSeen': now_ms(), 'updatedAt': now_ms() - session.started, 'mode': mode,
                'tempC': 65.0 if fire else 28.5, 'humi': 55.0, 'dhtOk': session.scenario != 'dht_error',
                'flameDO': 0 if fire else 1, 'flameAO': 3000 if fire else 900,
                'mq2AO': 1500 if gas else 300, 'fire': fire, 'gas': gas, 'tempHigh': fire,
                'humiLow': False, 'manualBtn': session.manual, 'resetBtn': mode == 'RESET',
                'pump': mode in ('MANUAL', 'ALARM') or (mode == 'SAFE' and session.pump),
                'buzzer': mode in ('MANUAL', 'ALARM', 'WARNING') or (mode == 'SAFE' and session.buzzer),
                'rgb': mode != 'SAFE', 'servoAngle': 90,
                'lastCmdId': (session.pending or {}).get('cmdId', ''), 'lastCmdStatus': 'APPLIED'}

    def poll(self, session):
        # Caller holds the session lock; one Firebase operation per session at a time.
        try:
            if session.kind == 'offline':
                return
            data = self.mock_sensor(session) if session.kind == 'mock' else session.client.get_sensor()
            if data is not None and not isinstance(data, dict):
                raise DeviceError('Dữ liệu ESP trên Firebase không đúng dạng object.')
            session.error = ''
            session.sensor = None if data is None else {key: data[key] for key in SENSOR_KEYS if key in data}
            session.seen_at = now_ms()
            if not session.online():
                session.armed = False
            if session.sensor:
                dedup = (data.get('bootId'), data.get('sequence'), data.get('updatedAt'), data.get('lastSeen'))
                if dedup != session.last_key and session.online():
                    self.store.add(session.kind, 'sensor', data.get('mode', 'UNKNOWN'), session.sensor)
                    session.last_key = dedup
            if session.pending and session.pending['status'] == 'PENDING':
                if data and data.get('lastCmdId') == session.pending['cmdId']:
                    status = data.get('lastCmdStatus', 'UNKNOWN')
                    session.pending['status'] = 'ACKNOWLEDGED' if status == 'APPLIED' else 'REJECTED'
                    session.pending['device_status'] = status
                    self.store.add(session.kind, 'command_result', session.pending['status'], session.pending)
        except DeviceError as exc:
            session.error = str(exc)
            session.armed = False
        except (sqlite3.Error, ValueError, TypeError):
            session.error = 'Không đọc/lưu được dữ liệu thiết bị. Kiểm tra định dạng dữ liệu và ổ đĩa.'
            session.armed = False
        if (session.pending and session.pending['status'] == 'PENDING' and
                now_ms() - session.pending['sent_at'] > COMMAND_TTL_MS + 5000):
            session.pending['status'] = 'TIMEOUT'
            self.store.add(session.kind, 'command_result', 'TIMEOUT', session.pending)

    def state(self, key):
        session = self.session(key)
        with session.lock:
            state = session.public()
        state['cnn_alarm'] = self.cnn_alarm.status(key)
        return state

    def arm(self, key, enabled):
        if type(enabled) is not bool:
            raise DeviceError('Giá trị mở điều khiển phải là boolean.')
        session = self.session(key)
        with session.lock:
            if enabled and not session.ready():
                raise DeviceError('Cần firmware tích hợp v2 và dữ liệu ESP mới trước khi mở điều khiển.')
            session.armed = enabled
            return session.public()

    def scenario(self, key, name):
        session = self.session(key)
        with session.lock:
            if session.kind != 'mock' or name not in ('normal', 'fire', 'smoke', 'dht_error', 'offline'):
                raise DeviceError('Tình huống mô phỏng không hợp lệ.')
            session.scenario = name
            self.poll(session)
            return session.public()

    def command(self, key, payload):
        action, value = payload.get('action'), payload.get('value')
        if action not in ('pump', 'buzzer', 'manualAlarm', 'resetAlarm') or type(value) is not bool:
            raise DeviceError('Lệnh không hợp lệ.')
        if action == 'resetAlarm' and not value:
            raise DeviceError('Reset phải có giá trị true.')
        session = self.session(key)
        with session.lock:
            self.poll(session)
            if not session.armed or not session.ready():
                raise DeviceError('Điều khiển đang khóa hoặc ESP chưa có dữ liệu mới.')
            if session.pending and session.pending['status'] == 'PENDING':
                raise DeviceError('Đang chờ ESP phản hồi lệnh trước.')
            if action in ('pump', 'buzzer') and session.sensor.get('mode') != 'SAFE':
                raise DeviceError('Bơm/còi riêng chỉ điều khiển trong SAFE; chế độ cảnh báo do ESP ưu tiên.')
            command = {'cmdId': 'web-' + secrets.token_hex(12), 'targetBootId': session.sensor['bootId'],
                       'expiresAtUptime': (int(session.sensor['updatedAt']) +
                                           max(0, now_ms() - int(session.sensor['lastSeen'])) + COMMAND_TTL_MS) % (2 ** 32),
                       'resetAlarm': False, action: value}
            session.pending = {'cmdId': command['cmdId'], 'action': action, 'value': value,
                               'status': 'PENDING', 'sent_at': now_ms()}
            self.store.add(session.kind, 'command', 'PENDING', session.pending)
            if session.kind == 'firebase':
                try:
                    session.client.send_command(command)
                except DeviceError:
                    session.pending['delivery_uncertain'] = True
                    session.armed = False
                    self.store.add(session.kind, 'command_result', 'DELIVERY_UNCERTAIN', session.pending)
                    raise DeviceError('Chưa xác nhận được việc gửi lệnh. Chờ phản hồi ESP; web không tự gửi lại.') from None
            else:
                if action == 'pump': session.pump = value
                if action == 'buzzer': session.buzzer = value
                if action == 'manualAlarm':
                    session.manual = value
                    if value: session.pump = session.buzzer = False
                if action == 'resetAlarm':
                    session.manual = session.pump = session.buzzer = False
                    session.reset_until = now_ms() + 5000
            if session.kind == 'mock':
                self.poll(session)
            return session.public()

    def run(self):
        while not self.stopped.wait(2):
            with self.lock:
                items = list(self.sessions.items())
            for key, session in items:
                if self.stopped.is_set():
                    break
                with session.lock:
                    if time.monotonic() - session.access > 8 * 3600:
                        session.kind, session.client, session.armed = 'offline', None, False
                        with self.lock:
                            self.sessions.pop(key, None)
                    else:
                        self.poll(session)

    def close(self):
        self.cnn_alarm.close()
        self.stopped.set()
        if self.worker:
            self.worker.join(timeout=8)
        if self.camera_worker:
            self.camera_worker.join(timeout=8)
