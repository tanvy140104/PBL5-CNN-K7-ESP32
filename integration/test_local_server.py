"""Offline contract checks; fake detections are not model evaluation results."""
import http.client
import json
import threading
import unittest

from local_server import MAX_UPLOAD, alarm_mode, make_server


class FakeDetector:
    info = {'run_id': 'FAKE_TEST_ONLY'}

    def infer(self, data, sensitivity="balanced"):
        if data != b'valid-test-image':
            raise ValueError('Invalid image')
        return {'mode': 'NO_DETECTION', 'detections': [], 'width': 100, 'height': 100, 'sensitivity':sensitivity}


class LocalContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0, FakeDetector())
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join()

    def call(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        result = response.status, response.read(), dict(response.getheaders())
        connection.close()
        return result

    def test_alarm_mapping(self):
        self.assertEqual(alarm_mode([]), 'NO_DETECTION')
        self.assertEqual(alarm_mode([{'name': 'smoke'}]), 'WARNING')
        self.assertEqual(alarm_mode([{'name': 'smoke'}, {'name': 'fire'}]), 'ALARM')

    def test_dashboard_reuses_embedded_web_without_cloud_scripts(self):
        status, data, headers = self.call('GET', '/')
        self.assertEqual(status, 200)
        text = data.decode('utf-8')
        for marker in ('id="temperature"', 'id="jetsonPanel"', 'id="espConnectConfigured"', 'src="/device.js"', 'id="aiPanel"', 'src="/local_ai.js"'):
            self.assertIn(marker, text)
        for marker in ('firebaseConfig', 'gstatic.com', '<script type="module">'):
            self.assertNotIn(marker, text)
        self.assertIn("connect-src 'self'", headers['Content-Security-Policy'])

    def test_health_and_prediction_contract(self):
        status, data, _ = self.call('GET', '/api/health')
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(data)['hardware_connected'])
        status, data, _ = self.call('POST', '/api/predict', b'valid-test-image', {'Content-Type': 'image/jpeg'})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['mode'], 'NO_DETECTION')

    def test_monitor_mode_has_no_local_inference(self):
        server=make_server(0,None)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            connection.request('GET','/api/health')
            response=connection.getresponse(); data=json.loads(response.read())
            self.assertFalse(data['local_inference_available'])
            connection.request('POST','/api/predict',b'x',{'Content-Type':'image/jpeg'})
            response=connection.getresponse();self.assertEqual(response.status,503);response.read()
            connection.close()
        finally:
            server.shutdown();server.server_close();worker.join()

    def test_persistent_connection_rechecks_each_request_cookie(self):
        _,_,a=self.call('GET','/');_,_,b=self.call('GET','/')
        connection=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=5)
        try:
            connection.request('POST','/api/device/connect',json.dumps({'mode':'mock'}),{'Content-Type':'application/json','Cookie':a['Set-Cookie'].split(';')[0]})
            response=connection.getresponse();self.assertEqual(response.status,200);response.read()
            connection.request('GET','/api/device',headers={'Cookie':b['Set-Cookie'].split(';')[0]})
            response=connection.getresponse();self.assertEqual(json.loads(response.read())['connection'],'offline')
        finally:connection.close()

    def test_http_connection_reuse_and_error_closes_cleanly(self):
        connection=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=5)
        try:
            connection.request('GET','/api/health');response=connection.getresponse();response.read();sock=connection.sock
            self.assertIsNotNone(sock)
            connection.request('GET','/api/health');response=connection.getresponse();response.read();self.assertIs(connection.sock,sock)
            connection.request('POST','/api/predict',b'bad',{'Content-Type':'image/jpeg'})
            response=connection.getresponse();self.assertEqual(response.status,400);response.read();self.assertTrue(response.will_close)
        finally:connection.close()

    def test_sensitivity_header_is_explicit_and_validated(self):
        headers={'Content-Type':'image/jpeg','X-AI-Sensitivity':'sensitive'}
        status,data,_=self.call('POST','/api/predict',b'valid-test-image',headers)
        self.assertEqual(status,200);self.assertEqual(json.loads(data)['sensitivity'],'sensitive')
        headers['X-AI-Sensitivity']='unknown'
        status,_,_=self.call('POST','/api/predict',b'valid-test-image',headers);self.assertEqual(status,400)

    def test_bad_image_is_error_not_no_detection(self):
        status, data, _ = self.call('POST', '/api/predict', b'invalid', {'Content-Type': 'image/jpeg'})
        self.assertEqual(status, 400)
        self.assertIn('error', json.loads(data))

    def test_origin_host_size_and_type_restrictions(self):
        cases = [({'Content-Type': 'image/jpeg', 'Origin': 'https://example.com'}, 403),
                 ({'Content-Type': 'image/jpeg', 'Host': 'example.com'}, 403),
                 ({'Content-Type': 'application/json'}, 415),
                 ({'Content-Type': 'image/jpeg', 'Content-Length': str(MAX_UPLOAD + 1)}, 413)]
        for headers, expected in cases:
            with self.subTest(expected=expected, headers=headers):
                status, _, _ = self.call('POST', '/api/predict', b'x', headers)
                self.assertEqual(status, expected)
        status, _, _ = self.call('GET', '/../../AGENTS.md')
        self.assertEqual(status, 404)

    def test_device_session_simulation_commands_and_csv_over_http(self):
        _, _, headers = self.call('GET', '/')
        cookie = headers['Set-Cookie'].split(';')[0]
        self.assertIn('HttpOnly', headers['Set-Cookie'])
        json_headers = {'Content-Type': 'application/json', 'Cookie': cookie}
        status, data, _ = self.call('POST', '/api/device/connect', json.dumps({'mode':'mock'}), json_headers)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(data)['online'])
        _, health_data, _ = self.call('GET', '/api/health', headers={'Cookie':cookie})
        self.assertFalse(json.loads(health_data)['hardware_connected'])
        self.assertTrue(json.loads(health_data)['device_online'])
        status, data, _ = self.call('POST', '/api/device/command', json.dumps({'action':'pump','value':True}), json_headers)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(data)['sensor']['pump'])
        status, data, headers = self.call('GET', '/api/history.csv', headers={'Cookie':cookie})
        self.assertEqual(status, 200)
        self.assertIn('attachment;', headers['Content-Disposition'])
        self.assertIn(',mock,', data.decode('utf-8-sig'))
        _, data, _ = self.call('GET', '/api/device')
        self.assertEqual(json.loads(data)['connection'], 'offline')


if __name__ == '__main__':
    unittest.main()
