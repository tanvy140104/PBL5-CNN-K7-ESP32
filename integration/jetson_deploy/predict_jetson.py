# Jetson integration source: https://github.com/BuiDoanAnhKhoa/fire-smoke-detection-jetson-nano
# Original author: BuiDoanAnhKhoa; commit ddbf7c45ce01ef9769ea5a33573bab33fa7123ef.
# Separate teammate camera component; laptop detection uses Tan Vy CustomCNN K7.
"""Run the project's static YOLOv8n TensorRT 8 engine on JetPack 4."""
import argparse
import ctypes
from contextlib import ExitStack, contextmanager
import time

import cv2
import numpy as np


SIZE = 416
CLASSES = ("fire", "smoke")
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2
CAMERA = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
    "video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
)


def preprocess(image):
    """Thu nhỏ đúng tỷ lệ và thêm viền xám để vừa đầu vào 416 × 416."""
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = cv2.resize(image, (width, height))
    # OpenCV đọc BGR. Engine nhận RGB theo thứ tự batch, kênh, cao, rộng.
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    return np.ascontiguousarray(rgb[None], dtype=np.float32) / 255, (scale, left, top)


def detect_boxes(output, transform):
    """Trả từng khung theo tọa độ ảnh gốc sau khi lọc trùng trong mỗi lớp."""
    scale, left, top = transform
    # Mỗi hàng chứa tâm x, tâm y, chiều rộng, chiều cao và hai điểm fire/smoke.
    rows = output[0].T
    labels = rows[:, 4:].argmax(axis=1)
    scores = rows[:, 4:].max(axis=1)
    for label, name in enumerate(CLASSES):
        mask = (labels == label) & (scores > CONFIDENCE_THRESHOLD)
        if not mask.any():
            continue
        boxes = rows[mask, :4].copy()
        # NMS nhận góc trên trái. YOLO trả tâm của mỗi khung.
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 0] = (boxes[:, 0] - left) / scale
        boxes[:, 1] = (boxes[:, 1] - top) / scale
        boxes[:, 2:] /= scale
        confidences = scores[mask].tolist()
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), confidences, CONFIDENCE_THRESHOLD, NMS_IOU_THRESHOLD)
        for i in np.asarray(keep).flatten():
            x, y, w, h = boxes[i]
            yield name, confidences[i], (x, y, w, h)


def draw(image, output, transform):
    found = []
    for name, score, (x, y, width, height) in detect_boxes(output, transform):
        caption = "{} {:.2f}".format(name, score)
        found.append(caption)
        color = (0, 100, 255) if name == "fire" else (255, 200, 0)
        cv2.rectangle(image, (int(x), int(y)), (int(x + width), int(y + height)), color, 2)
        cv2.putText(image, caption, (max(0, int(x)), max(18, int(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return found


@contextmanager
def open_engine(engine_path):
    """Nạp engine một lần. Hai vùng nhớ GPU được dùng lại cho mọi khung hình."""
    import tensorrt as trt
    cuda = ctypes.CDLL("libcudart.so.10.2")
    ptr = ctypes.c_void_p
    cuda.cudaMalloc.argtypes = [ctypes.POINTER(ptr), ctypes.c_size_t]
    cuda.cudaFree.argtypes = [ptr]
    cuda.cudaMemcpy.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int]
    cuda.cudaGetErrorString.argtypes = [ctypes.c_int]
    cuda.cudaGetErrorString.restype = ctypes.c_char_p

    def check(status):
        if status:
            raise RuntimeError(cuda.cudaGetErrorString(status).decode())

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as stream:
        engine = runtime.deserialize_cuda_engine(stream.read())
    if engine is None:
        raise RuntimeError("Could not load TensorRT engine")
    inp = engine.get_binding_index("images")
    out = engine.get_binding_index("output0")
    if min(inp, out) < 0 or engine.num_bindings != 2:
        raise RuntimeError("Expected bindings images and output0")
    for idx, shape in [(inp, (1, 3, SIZE, SIZE)), (out, (1, 6, 3549))]:
        if tuple(engine.get_binding_shape(idx)) != shape or engine.get_binding_dtype(idx) != trt.float32:
            raise RuntimeError("Unexpected binding shape or data type")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Could not allocate execution context")
    result = np.empty((1, 6, 3549), np.float32)
    bindings = [0, 0]
    with ExitStack() as allocations:
        for index, size in [(inp, 3 * SIZE * SIZE * 4), (out, result.nbytes)]:
            address = ptr()
            check(cuda.cudaMalloc(ctypes.byref(address), size))
            allocations.callback(cuda.cudaFree, address)
            bindings[index] = address.value

        def infer(tensor):
            # Chép ảnh lên GPU, chạy YOLO rồi đọc các dự đoán về CPU.
            check(cuda.cudaMemcpy(bindings[inp], tensor.ctypes.data, tensor.nbytes, HOST_TO_DEVICE))
            if not context.execute_v2(bindings):
                raise RuntimeError("TensorRT execution failed")
            check(cuda.cudaMemcpy(result.ctypes.data, bindings[out], result.nbytes, DEVICE_TO_HOST))
            return result

        yield infer


def run_detection(args, infer, publisher=None, streamer=None):
    camera = None
    try:
        if not args.image:
            camera = cv2.VideoCapture(CAMERA, cv2.CAP_GSTREAMER)
            if not camera.isOpened():
                raise RuntimeError("Could not open CSI camera through GStreamer")
        frames = 0
        start = time.monotonic()
        while True:
            if camera is None:
                image = cv2.imread(args.image)
            else:
                _, image = camera.read()
            if image is None:
                raise RuntimeError("Could not read input image or camera frame")
            tensor, transform = preprocess(image)
            predictions = infer(tensor)
            found = draw(image, predictions, transform)
            frames += 1
            avg_fps = frames / max(1e-6, time.monotonic() - start)
            if publisher is not None:
                publisher.publish(found, avg_fps)
            if streamer is not None:
                streamer.update(image)
            if args.image or frames == 1 or frames % 30 == 0:
                if not cv2.imwrite(args.output, image):
                    raise RuntimeError("Could not write " + args.output)
                print("frame={} avg_fps={:.1f} detections={}".format(
                    frames, avg_fps, found), flush=True)
            if args.show:
                preview = cv2.resize(image, (800, 450)) if camera is not None else image
                cv2.imshow("YOLOv8n - Fire / Smoke", preview)
                key = cv2.waitKey(1 if camera is not None else 0) & 0xff
                if key in (27, ord("q")):
                    break
            if args.image:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.release()
        if args.show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="best-416.engine")
    parser.add_argument("--image", help="Use a still image instead of the CSI camera")
    parser.add_argument("--output", default="result.jpg")
    parser.add_argument("--show", action="store_true", help="Preview detections on the Jetson desktop")
    parser.add_argument("--firebase-config", help="Optional JSON config to push fire/smoke status to Firebase")
    parser.add_argument("--stream-port", type=int, default=0, help="Optional HTTP port to stream live MJPEG video (e.g. 8080)")
    args = parser.parse_args()
    publisher = None
    streamer = None
    if args.firebase_config:
        from firebase_sync import FirebasePublisher
        publisher = FirebasePublisher(args.firebase_config)
    if args.stream_port > 0:
        from mjpeg_stream import MjpegStreamer
        streamer = MjpegStreamer(port=args.stream_port)
    try:
        with open_engine(args.engine) as infer:
            run_detection(args, infer, publisher=publisher, streamer=streamer)
    finally:
        if publisher is not None:
            publisher.close()
        if streamer is not None:
            streamer.close()


if __name__ == "__main__":
    main()
