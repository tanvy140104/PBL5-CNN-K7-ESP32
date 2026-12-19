import csv
import io
import json
import secrets
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from device_service import COMMAND_TTL_MS, DeviceError, DeviceService, EventStore, FirebaseREST, now_ms


class FakeFirebase:
    def __init__(self, config, email, password):
        self.data = {'integrationVersion': 2, 'bootId': 'test-boot', 'sequence': 1,
                     'lastSeen': now_ms(), 'updatedAt': 123400, 'mode': 'SAFE',
                     'tempC': 29, 'humi': 50, 'mq2AO': 300, 'pump': False, 'buzzer': False}
        self.sent = []
        self.fail = False

    def get_sensor(self):
        if self.fail:
            raise DeviceError('Fake connection failure')
        return dict(self.data)

    def send_command(self, command):
        self.sent.append(dict(command))


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.store = EventStore(':memory:')
        self.devices = DeviceService(self.store, {}, FakeFirebase, start_worker=False)
        self.key = 'browser-a'

    def tearDown(self):
        self.devices.close()
        self.store.close()

    def mock(self):
        return self.devices.connect(self.key, {'mode': 'mock'})

    def firebase(self):
        return self.devices.connect(self.key, {'mode': 'firebase', 'email': 'test@example.invalid', 'password': 'test-only'})

    def test_offline_never_connects_and_blocks_commands(self):
        self.assertFalse(self.devices.state(self.key)['online'])
        with self.assertRaises(DeviceError):
            self.devices.command(self.key, {'action': 'pump', 'value': True})
        self.assertEqual(self.store.rows(), [])

    def test_simulation_output_commands_and_history_are_explicitly_mock(self):
        self.assertTrue(self.mock()['online'])
        state = self.devices.command(self.key, {'action': 'pump', 'value': True})
        self.assertTrue(state['sensor']['pump'])
        self.assertEqual(state['last_command']['status'], 'ACKNOWLEDGED')
        self.assertEqual({r['source'] for r in self.store.rows()}, {'mock'})
        self.assertFalse(self.devices.state('browser-b')['online'])

    def test_simulation_alarm_priority_reset_hold_and_offline_lock(self):
        self.mock()
        state = self.devices.scenario(self.key, 'fire')
        self.assertEqual(state['sensor']['mode'], 'ALARM')
        with self.assertRaises(DeviceError):
            self.devices.command(self.key, {'action': 'pump', 'value': False})
        state = self.devices.command(self.key, {'action': 'manualAlarm', 'value': True})
        self.assertEqual(state['sensor']['mode'], 'MANUAL')
        state = self.devices.command(self.key, {'action': 'resetAlarm', 'value': True})
        self.assertEqual(state['sensor']['mode'], 'RESET')
        self.assertFalse(state['sensor']['pump'])
        session = self.devices.session(self.key)
        session.reset_until = now_ms() - 1
        self.devices.poll(session)
        self.assertEqual(session.sensor['mode'], 'ALARM')
        state = self.devices.scenario(self.key, 'offline')
        self.assertFalse(state['can_command'])
        self.assertFalse(state['armed'])

    def test_firebase_requires_arm_and_adds_boot_expiry_without_leftover_flags(self):
        state = self.firebase()
        self.assertTrue(state['firmware_ready'])
        self.assertFalse(state['can_command'])
        self.devices.arm(self.key, True)
        state = self.devices.command(self.key, {'action': 'pump', 'value': True})
        client = self.devices.session(self.key).client
        command = client.sent[-1]
        self.assertEqual(command['targetBootId'], 'test-boot')
        self.assertGreaterEqual(command['expiresAtUptime'], 123400 + COMMAND_TTL_MS)
        self.assertEqual(command['resetAlarm'], False)
        self.assertNotIn('manualAlarm', command)
        self.assertEqual(state['last_command']['status'], 'PENDING')
        with self.assertRaises(DeviceError):
            self.devices.command(self.key, {'action': 'buzzer', 'value': True})
        client.data.update(lastCmdId=command['cmdId'], lastCmdStatus='APPLIED')
        self.devices.poll(self.devices.session(self.key))
        self.assertEqual(self.devices.state(self.key)['last_command']['status'], 'ACKNOWLEDGED')

    def test_stale_data_legacy_and_network_failure_cannot_actuate(self):
        self.firebase()
        session = self.devices.session(self.key)
        self.devices.arm(self.key, True)
        session.client.data['lastSeen'] -= 60000
        self.devices.poll(session)
        self.assertFalse(self.devices.state(self.key)['can_command'])
        self.assertFalse(session.armed)
        session.client.data['lastSeen'] = now_ms()
        session.client.data.pop('integrationVersion')
        self.devices.poll(session)
        self.assertTrue(self.devices.state(self.key)['legacy_firmware'])
        with self.assertRaises(DeviceError):
            self.devices.arm(self.key, True)
        session.client.fail = True
        self.devices.poll(session)
        self.assertFalse(session.online())
        self.assertEqual(session.client.sent, [])

    def test_timeout_works_when_firebase_connection_fails(self):
        self.firebase()
        self.devices.arm(self.key, True)
        self.devices.command(self.key, {'action': 'pump', 'value': True})
        session = self.devices.session(self.key)
        session.pending['sent_at'] -= COMMAND_TTL_MS + 16000
        session.client.fail = True
        self.devices.poll(session)
        self.assertEqual(session.pending['status'], 'TIMEOUT')
        self.assertEqual(len(session.client.sent), 1)

    def test_uncertain_delivery_disarms_and_does_not_retry(self):
        self.firebase()
        self.devices.arm(self.key, True)
        session = self.devices.session(self.key)
        with patch.object(session.client, 'send_command', side_effect=DeviceError('test network timeout')) as send:
            with self.assertRaises(DeviceError):
                self.devices.command(self.key, {'action':'pump','value':True})
            self.devices.poll(session)
            self.assertEqual(send.call_count, 1)
        self.assertFalse(session.armed)
        self.assertEqual(session.pending['status'], 'PENDING')
        self.assertTrue(session.pending['delivery_uncertain'])

    def test_sensor_dedup_and_no_credentials_in_history(self):
        self.firebase()
        session = self.devices.session(self.key)
        self.devices.poll(session)
        self.devices.poll(session)
        self.assertEqual(len(self.store.rows()), 1)
        exported = self.store.csv_bytes().decode('utf-8-sig')
        self.assertNotIn('test-only', exported)
        self.assertNotIn('test@example.invalid', exported)
        row = list(csv.DictReader(io.StringIO(exported)))[0]
        self.assertEqual(row['source'], 'firebase')
        self.assertEqual(row['tempC'], '29')

    def test_bad_boolean_and_command_names_are_rejected(self):
        self.mock()
        for command in ({'action':'pump','value':'true'}, {'action':'servo','value':True}, {'action':'resetAlarm','value':False}):
            with self.subTest(command=command), self.assertRaises(DeviceError):
                self.devices.command(self.key, command)

    def test_history_persists_after_reopen(self):
        path = Path(__file__).parent / 'checks' / ('history-test-' + secrets.token_hex(8) + '.sqlite3')
        try:
            store = EventStore(path)
            store.add('mock', 'sensor', 'SAFE', {'tempC': 28})
            store.close()
            reopened = EventStore(path)
            self.assertEqual(reopened.rows()[0]['payload']['tempC'], 28)
            reopened.close()
        finally:
            path.unlink(missing_ok=True)


class FirebaseTransportTests(unittest.TestCase):
    def test_token_refresh_and_put_command_contract_without_network(self):
        responses = [{'idToken':'test-id', 'refreshToken':'test-refresh', 'expiresIn':'3600'},
                     {'id_token':'test-new-id', 'refresh_token':'test-new-refresh', 'expires_in':'3600'},
                     {'mode':'SAFE'}, {}]
        config = {'apiKey':'test-key', 'databaseURL':'https://test.invalid'}
        with patch.object(FirebaseREST, 'request', side_effect=responses) as request:
            client = FirebaseREST(config, 'test@example.invalid', 'test-only')
            client.expiry = 0
            self.assertEqual(client.get_sensor()['mode'], 'SAFE')
            client.send_command({'cmdId':'test-command', 'resetAlarm':True})
        self.assertIn('signInWithPassword', request.call_args_list[0].args[0])
        self.assertEqual(request.call_args_list[1].kwargs, {'form':True})
        self.assertIn('test-new-id', request.call_args_list[2].args[0])
        self.assertEqual(request.call_args_list[3].args[1], 'PUT')
        self.assertTrue(request.call_args_list[3].args[2]['resetAlarm'])

    def test_auth_errors_do_not_expose_tokens_or_response_body(self):
        error = urllib.error.HTTPError('https://test.invalid?auth=test-private-token', 403, 'private', {}, None)
        with patch('urllib.request.urlopen', side_effect=error):
            with self.assertRaises(DeviceError) as raised:
                FirebaseREST.request('https://test.invalid?auth=test-private-token')
        self.assertNotIn('test-private-token', str(raised.exception))
        self.assertIn('Rules', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
