"""Read-only adapter for the teammate Jetson publisher. No actuator interface."""
from device_service import DeviceError, FRESH_MS, finite, now_ms


def validate_camera(data):
    if not isinstance(data, dict):
        raise DeviceError('Chưa có dữ liệu Jetson tại /ai_camera/latest.')
    if type(data.get('fire')) is not bool or type(data.get('smoke')) is not bool:
        raise DeviceError('Dữ liệu Jetson thiếu trạng thái lửa/khói hợp lệ.')
    expected = 'FIRE_SMOKE' if data['fire'] and data['smoke'] else 'FIRE' if data['fire'] else 'SMOKE' if data['smoke'] else 'SAFE'
    if data.get('status') != expected:
        raise DeviceError('Trạng thái Jetson không khớp cờ lửa/khói.')
    for key in ('updatedAt', 'fireConf', 'smokeConf', 'fps'):
        if not finite(data.get(key)) or data[key] < 0:
            raise DeviceError('Dữ liệu Jetson thiếu thời gian/độ tin cậy/FPS hợp lệ.')
    if max(data['fireConf'], data['smokeConf']) > 1:
        raise DeviceError('Độ tin cậy Jetson phải trong khoảng 0 đến 1.')
    if data.get('source') != 'jetson-nano-yolov8n':
        raise DeviceError('Nguồn AI không đúng publisher Jetson YOLOv8n.')
    # Firebase may omit the child for an empty detections list.
    found = data.get('detections')
    if found is None:
        found = []
    if not isinstance(found, list) or len(found) > 200 or any(not isinstance(x,str) or len(x)>160 for x in found):
        raise DeviceError('Danh sách nhận diện Jetson không hợp lệ.')
    return {k:data[k] for k in ('status','fire','smoke','fireConf','smokeConf','fps','updatedAt','source')} | {'detections':found}


def camera_public(data, error):
    age = now_ms() - data['updatedAt'] if data else None
    online = bool(data and not error and -5000 <= age <= FRESH_MS)
    return {'online':online, 'status':data['status'] if online else 'UNKNOWN',
            'data':data, 'error':error, 'age_ms':age}


class CameraMonitor:
    def __init__(self, devices):
        self.devices = devices

    def poll(self, session):
        # Network outside ESP session lock: camera outages do not block ESP commands.
        with session.lock:
            if session.kind != 'firebase' or session.client is None:
                return
            client = session.client
        data, error = None, ''
        try:
            data = validate_camera(client.get_camera())
        except DeviceError as exc:
            error = str(exc)
        except (ValueError, TypeError, KeyError):
            error = 'Không đọc được dữ liệu Jetson đúng định dạng.'
        with session.lock:
            if session.client is not client or session.kind != 'firebase':
                return
            session.camera, session.camera_error = data, error
            if camera_public(data,error)['online'] and data != session.camera_logged:
                try:
                    self.devices.store.add('jetson', 'camera', data['status'], data)
                    session.camera_logged = data.copy()
                except Exception:
                    session.camera_error = 'Không lưu được lịch sử Jetson.'

    def run(self):
        while not self.devices.stopped.wait(2):
            with self.devices.lock:
                sessions = list(self.devices.sessions.values())
            for session in sessions:
                if self.devices.stopped.is_set():
                    return
                self.poll(session)
