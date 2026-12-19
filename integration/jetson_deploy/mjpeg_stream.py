# Jetson integration source: https://github.com/BuiDoanAnhKhoa/fire-smoke-detection-jetson-nano
# Original author: BuiDoanAnhKhoa; commit ddbf7c45ce01ef9769ea5a33573bab33fa7123ef.
# Separate teammate camera component; laptop detection uses Tan Vy CustomCNN K7.
"""Phát luồng video MJPEG nhẹ, độ trễ thấp từ Jetson Nano cho Web Dashboard.

Chỉ dùng thư viện chuẩn của Python (tương thích Python 3.6 trên JetPack 4.6.1).
Giới hạn FPS stream và nén JPEG gọn để tránh nghẽn bộ đệm Wi-Fi (USB RTL8188EUS).
"""
import http.server
import socket
import socketserver
import threading
import time

import cv2


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MjpegStreamer:
    """HTTP server nhẹ phát /video (MJPEG) và /snapshot.jpg với độ trễ thấp."""

    def __init__(self, port=8080, width=480, height=270, jpeg_quality=50, max_fps=8.0):
        self.port = int(port)
        self.size = (int(width), int(height))
        self.jpeg_quality = int(jpeg_quality)
        self.min_interval = 1.0 / max(1.0, float(max_fps))
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._jpeg = None
        self._seq = 0
        self._clients = 0
        self._last_encode_at = 0.0

        streamer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/snapshot.jpg"):
                    jpg = streamer.latest_jpeg()
                    if jpg is None:
                        self.send_error(503, "Camera frame not ready yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if not self.path.startswith("/video"):
                    self.send_error(404, "Use /video or /snapshot.jpg")
                    return

                # Giảm bộ đệm gửi TCP để tránh dồn khung cũ gây trễ hình trên Wi-Fi yếu.
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
                except OSError:
                    pass

                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                streamer._change_clients(1)
                last_seq = -1
                try:
                    while True:
                        jpg, last_seq = streamer._wait_next_jpeg(last_seq, timeout=2.0)
                        if jpg is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    streamer._change_clients(-1)

            def log_message(self, format, *args):
                pass

        self._server = _ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print("[Stream] MJPEG ready at http://0.0.0.0:{}/video ({}x{}, {}fps)".format(
            self.port, self.size[0], self.size[1], int(max_fps)), flush=True)

    def _change_clients(self, delta):
        with self._lock:
            self._clients = max(0, self._clients + delta)

    def _wait_next_jpeg(self, last_seq, timeout=2.0):
        with self._frame_ready:
            if self._seq == last_seq:
                self._frame_ready.wait(timeout=timeout)
            return self._jpeg, self._seq

    def latest_jpeg(self):
        with self._lock:
            return self._jpeg

    def update(self, image):
        """Chỉ nén tối đa max_fps khung/giây khi có người xem để nhẹ Wi-Fi và CPU."""
        now = time.monotonic()
        with self._lock:
            first_frame = self._jpeg is None
            has_clients = self._clients > 0
        if not first_frame:
            if not has_clients or (now - self._last_encode_at) < self.min_interval:
                return
        resized = cv2.resize(image, self.size)
        ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        jpg = encoded.tobytes()
        self._last_encode_at = now
        with self._frame_ready:
            self._jpeg = jpg
            self._seq += 1
            self._frame_ready.notify_all()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
