"""CNN HTTP lifecycle checks with a fake detector and an in-memory Firebase stand-in."""
import http.client
import json
import threading
import unittest

from device_service import DeviceService, EventStore
from local_server import make_server
from test_cnn_alarm import FakeFirebase, frame


class Detector:
    info = {'run_id': 'SYNTHETIC_HTTP_TEST_ONLY'}

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False

    def infer(self, data):
        if self.block:
            self.entered.set()
            if not self.release.wait(4):
                raise ValueError('Test did not release inference')
        return {**frame(), 'mode': 'ALARM'}


class CNNHTTPTests(unittest.TestCase):
    def setUp(self):
        self.store = EventStore(':memory:')
        self.devices = DeviceService(self.store, {}, FakeFirebase, start_worker=False)
        self.detector = Detector()
        self.server = make_server(0, self.detector, self.devices)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.cookie = None
        _, _, headers = self.call('GET', '/api/health')
        self.cookie = headers['Set-Cookie'].split(';')[0]
        self.key = self.cookie.split('=', 1)[1]
        self.devices.connect(self.key, {'mode': 'firebase', 'email': 'test@example.invalid', 'password': 'test-only'})

    def tearDown(self):
        self.detector.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()
        self.devices.close()
        self.store.close()

    def call(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=6)
        request_headers = dict(headers or {})
        if self.cookie:
            request_headers['Cookie'] = self.cookie
        try:
            connection.request(method, path, body, request_headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read()), dict(response.getheaders())
        finally:
            connection.close()

    def predict(self, stream='test-source'):
        return self.call('POST', '/api/predict', b'fake-test-frame',
                         {'Content-Type': 'image/jpeg', 'X-AI-Stream': stream, 'X-AI-Source': 'image'})

    def stop(self, stream='test-source'):
        return self.call('POST', '/api/cnn/stop', json.dumps({'stream': stream}), {'Content-Type': 'application/json'})

    def test_inference_automatically_queues_alarm_and_stop_clears_it(self):
        code, result, _ = self.predict()
        self.assertEqual(code, 200)
        self.assertTrue(result['hardware_alarm']['nearFire'])
        self.devices.cnn_alarm.publish_pending()
        client = self.devices.session(self.key).client
        self.assertTrue(client.sent[-1]['nearFire'])
        self.assertEqual(self.stop()[0], 200)
        self.devices.cnn_alarm.publish_pending()
        self.assertFalse(client.sent[-1]['active'])
        self.assertEqual(self.predict()[0], 409)
        self.assertEqual(self.predict('new-source')[0], 200)

    def test_stop_during_inference_prevents_late_alarm(self):
        self.detector.block = True
        result = []
        request = threading.Thread(target=lambda: result.append(self.predict()))
        request.start()
        self.assertTrue(self.detector.entered.wait(2))
        self.assertEqual(self.stop()[0], 200)
        self.detector.release.set()
        request.join(timeout=4)
        self.assertFalse(request.is_alive())
        self.assertEqual(result[0][1]['hardware_alarm']['status'], 'cancelled')
        self.devices.cnn_alarm.publish_pending()
        self.assertEqual(self.devices.session(self.key).client.sent, [])

    def test_stop_validates_stream_and_origin(self):
        self.assertEqual(self.stop(['invalid'])[0], 400)
        self.assertEqual(self.call('POST', '/api/cnn/stop', json.dumps({'stream':'valid'}),
                                  {'Content-Type':'application/json', 'Origin':'https://example.invalid'})[0], 403)


if __name__ == '__main__':
    unittest.main()
