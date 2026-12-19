"""Offline behavior checks. Synthetic boxes are not CNN accuracy measurements."""
import unittest
from unittest.mock import patch

from cnn_alarm import ALARM_TTL_MS, AlarmPolicy
from device_service import DeviceService, EventStore, now_ms


def frame(name='fire', box=(10, 10, 60, 60)):
    return {'width': 100, 'height': 100, 'detections': [] if name is None else
            [{'name': name, 'box_xyxy': list(box), 'score': 0.99}]}


class PolicyTests(unittest.TestCase):
    def test_large_fire_needs_three_matching_live_frames(self):
        policy = AlarmPolicy()
        for i in range(3):
            state = policy.update(frame(), 'webcam', i*300)
            self.assertTrue(state['fire'])
            self.assertEqual(state['nearFire'], i == 2)
        self.assertEqual(state['fireAreaPermille'], 250)
        state = policy.update(frame(None), 'webcam', 1000)
        self.assertFalse(state['nearFire'])
        self.assertFalse(state['fire'])

    def test_small_fire_and_smoke_never_request_near_fire_buzzer(self):
        policy = AlarmPolicy()
        for i in range(4):
            self.assertFalse(policy.update(frame('fire', (0, 0, 10, 10)), 'video', i*200)['nearFire'])
        for i in range(3):
            state = policy.update(frame('smoke'), 'video', 1000+i*200)
            self.assertEqual(state['smoke'], i == 2)
            self.assertFalse(state['nearFire'])

    def test_area_boundary_static_image_and_clipping(self):
        self.assertFalse(AlarmPolicy().update(frame('fire', (0, 0, 14.9, 100)), 'image', 0)['nearFire'])
        state = AlarmPolicy().update(frame('fire', (0, 0, 15, 100)), 'image', 0)
        self.assertTrue(state['nearFire'])
        self.assertEqual(state['fireAreaPermille'], 150)
        self.assertEqual(AlarmPolicy().update(frame('fire', (-50, -50, 200, 200)), 'image', 0)['fireAreaPermille'], 1000)

    def test_frame_gap_position_jump_and_invalid_boxes_reset_confirmation(self):
        policy = AlarmPolicy()
        policy.update(frame(), 'video', 0)
        policy.update(frame(), 'video', 100)
        self.assertFalse(policy.update(frame(), 'video', 6000)['nearFire'])
        self.assertFalse(policy.update(frame('fire', (60, 60, 100, 100)), 'video', 6200)['nearFire'])
        state = policy.update(frame('fire', (float('nan'), 0, 100, 100)), 'video', 6400)
        self.assertFalse(state['fire'])
        self.assertEqual(state['near_streak'], 0)


class FakeFirebase:
    def __init__(self, config, email, password):
        self.data = {'integrationVersion': 2, 'cnnAlarmSupported': True, 'bootId': 'test-boot',
                     'lastSeen': now_ms(), 'updatedAt': 100000, 'sequence': 1, 'mode': 'SAFE'}
        self.sent = []

    def get_sensor(self):
        return dict(self.data)

    def send_cnn_alarm(self, payload):
        self.sent.append(dict(payload))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.store = EventStore(':memory:')
        self.devices = DeviceService(self.store, {}, FakeFirebase, start_worker=False)
        self.key = 'test-browser'
        self.devices.connect(self.key, {'mode': 'firebase', 'email': 'test@example.invalid', 'password': 'test-only'})
        self.bridge = self.devices.cnn_alarm
        self.client = self.devices.session(self.key).client

    def tearDown(self):
        self.devices.close()
        self.store.close()

    def test_latest_result_is_sent_separately_without_manual_arm_or_pump_command(self):
        ticket = self.bridge.begin(self.key, 'stream-1')
        self.bridge.submit(ticket, frame(), 'image')
        self.assertEqual(self.client.sent, [])
        self.bridge.publish_pending()
        payload = self.client.sent[-1]
        self.assertTrue(payload['nearFire'])
        self.assertEqual(payload['targetBootId'], 'test-boot')
        self.assertLessEqual(payload['expiresAtUptime'], 100100+ALARM_TTL_MS)
        self.assertNotIn('pump', payload)
        self.assertNotIn('buzzer', payload)
        self.assertFalse(self.devices.state(self.key)['armed'])
        self.bridge.submit(ticket, frame(None), 'image')
        self.bridge.publish_pending()
        self.assertFalse(self.client.sent[-1]['nearFire'])

    def test_stop_invalidates_delayed_inference_and_clears_retained_alarm(self):
        ticket = self.bridge.begin(self.key, 'stream-1')
        self.bridge.submit(ticket, frame(), 'image')
        self.bridge.publish_pending()
        old_expiry = self.client.sent[-1]['expiresAtUptime']
        self.bridge.stop(self.key, 'stream-1')
        self.assertEqual(self.bridge.submit(ticket, frame(), 'image')['status'], 'cancelled')
        self.assertIsNone(self.bridge.begin(self.key, 'stream-1'))
        self.bridge.publish_pending()
        self.assertFalse(self.client.sent[-1]['active'])
        self.assertEqual(self.client.sent[-1]['expiresAtUptime'], old_expiry)
        self.assertIsNotNone(self.bridge.begin(self.key, 'stream-2'))

    def test_mock_stale_and_old_firmware_do_not_publish(self):
        session = self.devices.session(self.key)
        for case in ('stale', 'firmware', 'mock'):
            with self.subTest(case=case):
                session.sensor = dict(self.client.data)
                session.kind = 'firebase'
                if case == 'stale': session.sensor['lastSeen'] -= 20000
                elif case == 'firmware': session.sensor.pop('cnnAlarmSupported')
                else: session.kind = 'mock'
                result = self.bridge.submit(self.bridge.begin(self.key, 'stream-'+case), frame(), 'image')
                self.assertIn(result['status'], ('disconnected', 'firmware_update_required'))
                self.bridge.publish_pending()
                self.assertEqual(self.client.sent, [])

    def test_stop_from_another_browser_does_not_clear_owner(self):
        ticket = self.bridge.begin(self.key, 'stream-owner')
        self.bridge.submit(ticket, frame(), 'image')
        self.bridge.stop('other-browser', 'other-stream')
        self.bridge.publish_pending()
        self.assertTrue(self.client.sent[-1]['nearFire'])

    def test_switching_to_simulation_clears_real_alarm_and_blocks_inflight_result(self):
        ticket = self.bridge.begin(self.key, 'real-source')
        self.bridge.submit(ticket, frame(), 'image')
        self.bridge.publish_pending()
        self.devices.connect(self.key, {'mode': 'mock'})
        self.assertEqual(self.bridge.submit(ticket, frame(), 'image')['status'], 'cancelled')
        self.bridge.publish_pending()
        self.assertFalse(self.client.sent[-1]['active'])

    def test_uptime_wraparound_and_failure_are_observable(self):
        session = self.devices.session(self.key)
        session.sensor['updatedAt'] = 2**32-1000
        session.sensor['lastSeen'] = 1234567
        with patch('device_service.now_ms', return_value=1234567), patch('cnn_alarm.now_ms', return_value=1234567):
            state = self.bridge.submit(self.bridge.begin(self.key, 'wrap'), frame(), 'image')
        self.bridge.publish_pending()
        self.assertEqual(self.client.sent[-1]['expiresAtUptime'], 9000)
        from device_service import DeviceError
        with patch.object(self.client, 'send_cnn_alarm', side_effect=DeviceError('Test network unavailable')):
            with patch('device_service.now_ms', return_value=1234567), patch('cnn_alarm.now_ms', return_value=1234567):
                self.bridge.submit(self.bridge.begin(self.key, 'failure'), frame(), 'image')
            self.bridge.publish_pending()
        self.assertEqual(self.bridge.status(self.key)['status'], 'error')


if __name__ == '__main__':
    unittest.main()
