"""Contract tests only; no real Firebase, Jetson or actuator commands."""
import threading
import unittest
from unittest.mock import patch
from camera_monitor import validate_camera, camera_public
from device_service import DeviceService, EventStore, FirebaseREST, DeviceError, now_ms
from test_device_service import FakeFirebase


def sample(**changes):
    data = dict(status='FIRE',fire=True,smoke=False,fireConf=.86,smokeConf=0,fps=24.5,
                updatedAt=now_ms(), source='jetson-nano-yolov8n',detections=['fire 0.86'])
    data.update(changes)
    return data


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.store=EventStore(':memory:')
        self.devices=DeviceService(self.store,{},FakeFirebase,start_worker=False)
        self.devices.connect('a',dict(mode='firebase',email='test@example.invalid',password='test-only'))
        self.session=self.devices.session('a')
        self.session.client.get_camera=lambda:sample()

    def tearDown(self):
        self.devices.close(); self.store.close()

    def test_camera_works_when_esp_is_offline_and_never_sends_commands(self):
        self.session.client.data['lastSeen']-=60000
        self.devices.poll(self.session)
        self.devices.camera_monitor.poll(self.session)
        state=self.devices.state('a')
        self.assertFalse(state['online'])
        self.assertTrue(state['jetson']['online'])
        self.assertEqual(state['jetson']['status'],'FIRE')
        self.assertFalse(state['can_command'])
        self.assertEqual(self.session.client.sent,[])

    def test_camera_error_is_separate_from_esp_control_state(self):
        self.devices.arm('a',True)
        self.session.client.get_camera=lambda:None
        self.devices.camera_monitor.poll(self.session)
        state=self.devices.state('a')
        self.assertTrue(state['can_command'])
        self.assertFalse(state['jetson']['online'])
        self.assertTrue(state['jetson']['error'])
        self.assertEqual(self.session.client.sent,[])

    def test_stale_or_future_safe_is_unknown_and_not_logged(self):
        for stamp in (now_ms()-16000,now_ms()+60000):
            data=sample(status='SAFE',fire=False,fireConf=0,detections=[],updatedAt=stamp)
            self.session.client.get_camera=lambda:data
            self.devices.camera_monitor.poll(self.session)
            self.assertEqual(self.devices.state('a')['jetson']['status'],'UNKNOWN')
        self.assertFalse(any(r['source']=='jetson' for r in self.store.rows()))

    def test_invalid_payloads_and_conflicting_status_rejected(self):
        for changes in ({'status':'SAFE'},{'fire':1},{'fps':float('nan')},{'fireConf':2},
                        {'updatedAt':True},{'source':'unknown'},{'detections':'fire'}):
            with self.subTest(changes=changes),self.assertRaises(DeviceError):
                validate_camera(sample(**changes))

    def test_dedup_history_and_session_isolation(self):
        data=sample();self.session.client.get_camera=lambda:data
        self.devices.camera_monitor.poll(self.session)
        self.devices.camera_monitor.poll(self.session)
        self.assertEqual(len([r for r in self.store.rows() if r['source']=='jetson']),1)
        self.assertFalse(self.devices.state('b')['jetson']['online'])
        self.assertNotIn('test-only',self.store.csv_bytes().decode('utf-8-sig'))

    def test_disconnect_during_request_discards_old_response_without_blocking(self):
        entered,release=threading.Event(),threading.Event()
        def delayed():
            entered.set(); release.wait(3); return sample()
        self.session.client.get_camera=delayed
        worker=threading.Thread(target=self.devices.camera_monitor.poll,args=(self.session,))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            # This acquires the ESP lock while the camera request is in flight.
            self.devices.connect('a',{'mode':'offline'})
        finally:
            release.set();worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(self.devices.state('a')['jetson']['online'])

    def test_firebase_safe_without_empty_detection_child_is_valid_but_stale_stays_unknown(self):
        data=sample(status='SAFE',fire=False,fireConf=0,detections=[])
        data.pop('detections')
        parsed=validate_camera(data)
        self.assertEqual(parsed['detections'],[])
        self.assertEqual(camera_public(parsed,'')['status'],'SAFE')
        parsed['updatedAt']-=60000
        self.assertEqual(camera_public(parsed,'')['status'],'UNKNOWN')
        data['detections']=None
        self.assertEqual(validate_camera(data)['detections'],[])

    def test_firebase_camera_transport_get_only(self):
        responses=[dict(idToken='test-token',refreshToken='test-refresh',expiresIn=3600),sample()]
        with patch.object(FirebaseREST,'request',side_effect=responses) as request:
            client=FirebaseREST(dict(apiKey='test',databaseURL='https://test.invalid'),'x','y')
            client.get_camera()
        self.assertIn('/ai_camera/latest.json?',request.call_args.args[0])
        self.assertEqual(len(request.call_args.args),1)
        self.assertNotIn('/commands',request.call_args.args[0])

if __name__=='__main__': unittest.main()
