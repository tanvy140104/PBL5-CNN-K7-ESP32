"""CNN K7 to TFT/buzzer bridge. Image size is a heuristic, never a metric distance."""
from collections import OrderedDict
import math
import re
import secrets
import threading
import time

from device_service import DeviceError, finite, now_ms

NEAR_AREA_RATIO = 0.15
CONFIRM_FRAMES = 3
MAX_FRAME_GAP_MS = 5000
ALARM_TTL_MS = 10000
PUBLISH_INTERVAL_S = 0.5


def iou(a, b):
    if a is None or b is None:
        return 0
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0


class AlarmPolicy:
    def __init__(self):
        self.last_ms = None
        self.source = None
        self.near_box = self.smoke_box = None
        self.near_streak = self.smoke_streak = 0

    def update(self, result, source, stamp):
        if self.source != source or self.last_ms is None or not 0 <= stamp-self.last_ms <= MAX_FRAME_GAP_MS:
            self.__init__()
        self.source, self.last_ms = source, stamp
        width, height = result.get('width'), result.get('height')
        if not finite(width) or not finite(height) or min(width, height) <= 0:
            raise ValueError('CNN thiếu kích thước ảnh để tính tỷ lệ vùng lửa.')
        boxes = {'fire': [], 'smoke': []}
        for item in result.get('detections', []):
            name, box = item.get('name'), item.get('box_xyxy')
            if name not in boxes or not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            if not all(finite(v) for v in box) or not finite(item.get('score')) or not 0 <= item['score'] <= 1:
                continue
            clipped = (max(0, min(1, box[0]/width)), max(0, min(1, box[1]/height)),
                       max(0, min(1, box[2]/width)), max(0, min(1, box[3]/height)))
            if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                boxes[name].append(clipped)
        area = lambda b: (b[2]-b[0])*(b[3]-b[1])
        fire_box = max(boxes['fire'], key=area, default=None)
        smoke_box = max(boxes['smoke'], key=area, default=None)
        ratio = area(fire_box) if fire_box else 0
        near_box = fire_box if ratio >= NEAR_AREA_RATIO else None
        for name, box in (('near', near_box), ('smoke', smoke_box)):
            previous, streak = getattr(self, name+'_box'), getattr(self, name+'_streak')
            streak = (streak+1 if iou(previous, box) >= 0.2 else 1) if box else 0
            setattr(self, name+'_box', box)
            setattr(self, name+'_streak', streak)
        required = 1 if source == 'image' else CONFIRM_FRAMES
        return {'active': True, 'fire': fire_box is not None, 'smoke': self.smoke_streak >= required,
                'nearFire': self.near_streak >= required, 'fireAreaPermille': math.floor(ratio*1000+1e-8),
                'near_streak': self.near_streak, 'smoke_streak': self.smoke_streak,
                'required_frames': required, 'near_area_threshold': NEAR_AREA_RATIO,
                'distance_method': 'bounding_box_area_heuristic', 'source': source}


class CNNAlarmBridge:
    """One latest frame, one writer: a stopped/expired frame cannot renew its lease."""
    def __init__(self, devices, start_worker=True):
        self.devices = devices
        self.lock = threading.RLock()
        self.current = None
        self.cancelled = OrderedDict()
        self.policy = AlarmPolicy()
        self.pending = None
        self.last_transport = None
        self.states = {}
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.worker = None
        if start_worker:
            self.worker = threading.Thread(target=self.run, daemon=True, name='cnn-alarm-publish')
            self.worker.start()

    def begin(self, key, stream):
        if not isinstance(stream, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', stream):
            raise ValueError('Mã luồng CNN không hợp lệ.')
        ticket = key, stream
        with self.lock:
            if ticket in self.cancelled:
                return None
            if self.current != ticket:
                self.policy = AlarmPolicy()
                self.pending = None
                self.current = ticket
            return ticket

    def transport(self, key):
        session = self.devices.session(key)
        with session.lock:
            if session.kind != 'firebase' or not session.ready() or session.client is None:
                return None, 'disconnected'
            if session.sensor.get('cnnAlarmSupported') is not True:
                return None, 'firmware_update_required'
            sensor = session.sensor
            uptime = int(sensor['updatedAt']) + max(0, now_ms()-int(sensor['lastSeen']))
            return (session.client, {'targetBootId': sensor['bootId'],
                                     'expiresAtUptime': (uptime+ALARM_TTL_MS) % 2**32}), None

    def submit(self, ticket, result, source):
        if ticket is None:
            return {'status': 'cancelled'}
        key = ticket[0]
        with self.lock:
            if self.current != ticket or ticket in self.cancelled:
                return {'status': 'cancelled'}
            state = self.policy.update(result, source, now_ms())
        transport, error = self.transport(key)
        with self.lock:
            if self.current != ticket or ticket in self.cancelled:
                return {'status': 'cancelled'}
            state['status'] = error or 'queued'
            if transport:
                client, target = transport
                payload = {'schemaVersion': 1, 'publisher': 'CNN_K7', 'eventId': secrets.token_hex(12),
                           **target, **{k: state[k] for k in ('active', 'fire', 'smoke', 'nearFire', 'fireAreaPermille')}}
                self.pending = (key, client, payload)
                self.last_transport = key, client, payload
                state['event_id'] = payload['eventId']
                self.wake.set()
            self.states[key] = state
            return dict(state)

    def stop(self, key, stream):
        if not isinstance(stream, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', stream):
            raise ValueError('Mã luồng CNN không hợp lệ.')
        ticket = key, stream
        with self.lock:
            self.cancelled[ticket] = None
            while len(self.cancelled) > 128:
                self.cancelled.popitem(last=False)
            if self.current != ticket:
                return self.status(key)
            self.current = None
            self.policy = AlarmPolicy()
            self.pending = None
            state = {'status': 'stopped', 'active': False, 'fire': False, 'smoke': False, 'nearFire': False}
            if self.last_transport and self.last_transport[0] == key:
                _, client, previous = self.last_transport
                payload = {**previous, **{k: False for k in ('active', 'fire', 'smoke', 'nearFire')},
                           'fireAreaPermille': 0, 'eventId': secrets.token_hex(12)}
                self.pending = key, client, payload
                state['event_id'] = payload['eventId']
                self.wake.set()
            self.states[key] = state
            return dict(state)

    def status(self, key):
        with self.lock:
            return dict(self.states.get(key, {'status': 'idle'}))

    def disconnect(self, key):
        with self.lock:
            current = self.current
        if current and current[0] == key:
            self.stop(*current)

    def publish_pending(self):
        with self.lock:
            item, self.pending = self.pending, None
        if item is None:
            return
        key, client, payload = item
        error = None
        try:
            client.send_cnn_alarm(payload)
        except DeviceError as exc:
            error = str(exc)
        except Exception:
            error = 'Không gửi được cảnh báo CNN đến ESP.'
        with self.lock:
            state = self.states.get(key, {})
            if state.get('event_id') == payload['eventId']:
                state['status'] = 'error' if error else ('sent' if payload['active'] else 'stopped')
                state['error'] = error or ''

    def run(self):
        while not self.closed.is_set():
            if self.wake.wait(0.5):
                self.wake.clear()
                self.publish_pending()
                self.closed.wait(PUBLISH_INTERVAL_S)

    def close(self):
        with self.lock:
            current = self.current
        if current:
            self.stop(*current)
        self.closed.set()
        self.wake.set()
        if self.worker:
            self.worker.join(timeout=8)
            # The worker is the only writer; do not race its final HTTP request.
            if not self.worker.is_alive():
                self.publish_pending()
