# Jetson integration source: https://github.com/BuiDoanAnhKhoa/fire-smoke-detection-jetson-nano
# Original author: BuiDoanAnhKhoa; commit ddbf7c45ce01ef9769ea5a33573bab33fa7123ef.
# Separate teammate camera component; laptop detection uses Tan Vy CustomCNN K7.
"""Đẩy trạng thái nhận diện lửa/khói từ Jetson Nano lên Firebase Realtime Database.

Chỉ dùng thư viện chuẩn của Python (tương thích Python 3.6 trên JetPack 4.6.1).
Chạy gửi mạng trên luồng nền để không làm giảm FPS của vòng lặp TensorRT.
"""
import json
import threading
import time
import urllib.error
import urllib.request


AUTH_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={}"
TOKEN_TTL_SECONDS = 50 * 60


def build_ai_payload(found, fps):
    """Chuyển danh sách nhãn (vd: ['fire 0.86']) thành JSON gọn gửi lên Firebase."""
    fire_conf = 0.0
    smoke_conf = 0.0
    for entry in found:
        parts = entry.split()
        if len(parts) != 2:
            continue
        label, score = parts[0], float(parts[1])
        if label == "fire" and score > fire_conf:
            fire_conf = score
        elif label == "smoke" and score > smoke_conf:
            smoke_conf = score

    has_fire = fire_conf > 0.0
    has_smoke = smoke_conf > 0.0
    if has_fire and has_smoke:
        status = "FIRE_SMOKE"
    elif has_fire:
        status = "FIRE"
    elif has_smoke:
        status = "SMOKE"
    else:
        status = "SAFE"

    return {
        "status": status,
        "fire": has_fire,
        "smoke": has_smoke,
        "fireConf": round(fire_conf, 2),
        "smokeConf": round(smoke_conf, 2),
        "detections": list(found),
        "fps": round(float(fps), 1),
        "source": "jetson-nano-yolov8n",
        "updatedAt": int(time.time() * 1000),
    }


def _http_json(url, payload, method="POST", timeout=5):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


class FirebasePublisher:
    """Gửi trạng thái AI mới nhất lên nhánh /ai_camera/latest mà không chặn camera."""

    def __init__(self, config_path, min_interval=1.0):
        with open(config_path, "r") as stream:
            cfg = json.load(stream)
        self.api_key = cfg["apiKey"].strip()
        self.database_url = cfg["databaseURL"].strip().rstrip("/")
        self.email = cfg["email"].strip()
        self.password = cfg["password"]
        path = cfg.get("path", "/ai_camera/latest").strip()
        self.path = path if path.startswith("/") else "/" + path
        self.min_interval = float(min_interval)

        self._id_token = ""
        self._token_expiry = 0.0
        self._lock = threading.Lock()
        self._pending = None
        self._last_status = None
        self._last_sent_at = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _ensure_token(self):
        now = time.monotonic()
        if self._id_token and now < self._token_expiry:
            return self._id_token
        data = _http_json(
            AUTH_URL.format(self.api_key),
            {
                "email": self.email,
                "password": self.password,
                "returnSecureToken": True,
            },
            method="POST",
        )
        token = data.get("idToken", "")
        if not token:
            raise RuntimeError("Firebase Auth did not return idToken")
        self._id_token = token
        self._token_expiry = now + TOKEN_TTL_SECONDS
        print("[Firebase] Login OK", flush=True)
        return token

    def _push_once(self, payload):
        token = self._ensure_token()
        url = "{}{}.json?auth={}".format(self.database_url, self.path, token)
        try:
            _http_json(url, payload, method="PUT")
        except urllib.error.HTTPError as err:
            if err.code == 401:
                self._id_token = ""
                token = self._ensure_token()
                url = "{}{}.json?auth={}".format(self.database_url, self.path, token)
                _http_json(url, payload, method="PUT")
            else:
                raise

    def publish(self, found, fps):
        """Ghi nhận kết quả mới nhất; luồng nền sẽ gửi ngay khi đổi trạng thái hoặc mỗi 1 giây."""
        payload = build_ai_payload(found, fps)
        now = time.monotonic()
        with self._lock:
            self._pending = payload
            urgent = payload["status"] != self._last_status
        if urgent or (now - self._last_sent_at) >= self.min_interval:
            self._wake.set()

    def _worker(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=self.min_interval)
            self._wake.clear()
            with self._lock:
                payload = self._pending
                self._pending = None
            if payload is None:
                continue
            try:
                self._push_once(payload)
                self._last_status = payload["status"]
                self._last_sent_at = time.monotonic()
            except Exception as exc:
                print("[Firebase] Upload warning: {}".format(exc), flush=True)

    def flush(self, timeout=5.0):
        """Chờ gửi nốt gói tin cuối (hữu ích khi chạy thử 1 ảnh tĩnh --image)."""
        self._wake.set()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = self._pending
            if pending is None and self._last_sent_at > 0:
                return
            time.sleep(0.05)

    def close(self):
        self.flush(timeout=3.0)
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)
