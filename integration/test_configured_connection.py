"""Explicit local login: no secrets in HTTP responses and no actuator commands."""
import http.client,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import Mock
from configured_connection import load_configured_login
from device_service import DeviceError,DeviceService,EventStore,load_firebase_config
from local_server import make_server
from test_device_service import FakeFirebase

class ConfiguredLoginTests(unittest.TestCase):
    def test_loader_requires_same_firebase_project_and_safely_parses_password(self):
        with tempfile.TemporaryDirectory(prefix='firebase-config-test-') as directory:
            root=Path(directory);(root/'include').mkdir();(root/'src').mkdir()
            web=root/'index.html'
            web.write_text('const firebaseConfig = {apiKey:"test-key",databaseURL:"https://fixture.firebaseio.com"};',encoding='utf-8')
            header=root/'include/secrets.h'
            content='#define FIREBASE_API_KEY "test-key"\n#define FIREBASE_USER_EMAIL "test@example.invalid"\n#define FIREBASE_USER_PASSWORD '+json.dumps('test-quoted"password')+'\n'
            header.write_text(content,encoding='utf-8')
            (root/'src/main.cpp').write_text('#define FIREBASE_HOST "fixture.firebaseio.com"',encoding='utf-8')
            login=load_configured_login(web)
            self.assertEqual(login['password'],'test-quoted"password')
            header.write_text(content.replace('test-key','different-key'),encoding='utf-8')
            with self.assertRaises(DeviceError) as raised:load_configured_login(web)
            self.assertNotIn('password',str(raised.exception))

    def test_published_json_style_config_works_without_private_file(self):
        with tempfile.TemporaryDirectory(prefix='firebase-template-test-') as directory:
            web=Path(directory)/'index.html';fields={'apiKey':'YOUR_FIREBASE_API_KEY','databaseURL':'https://example.firebaseio.com'}
            web.write_text('const firebaseConfig = '+json.dumps(fields)+';',encoding='utf-8')
            self.assertEqual(load_firebase_config(web),fields)

    def test_private_local_config_overrides_published_template(self):
        with tempfile.TemporaryDirectory(prefix='firebase-local-test-') as directory:
            root=Path(directory);web=root/'index.html'
            web.write_text('const firebaseConfig={apiKey:"YOUR_KEY",databaseURL:"https://example.firebaseio.com"};',encoding='utf-8')
            private={'apiKey':'fixture-private-key','databaseURL':'https://fixture.firebaseio.com'}
            (root/'firebase-config.local.json').write_text(json.dumps(private),encoding='utf-8')
            self.assertEqual(load_firebase_config(web),private)
            (root/'firebase-config.local.json').write_text('not-json',encoding='utf-8')
            with self.assertRaises(DeviceError):load_firebase_config(web)

    def test_explicit_post_connects_but_never_arms_or_returns_credentials(self):
        store=EventStore(':memory:');devices=DeviceService(store,{},FakeFirebase,start_worker=False)
        loader=Mock(return_value=dict(mode='firebase',email='test@example.invalid',password='test-only-private'))
        server=make_server(0,devices=devices,configured_login=loader)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
        try:
            connection.request('GET','/')
            response=connection.getresponse();page=response.read()
            cookie=response.getheader('Set-Cookie').split(';')[0]
            self.assertEqual(loader.call_count,0)
            self.assertNotIn(b'local_ai.js',page)
            for origin,status in [('https://foreign.invalid',403),(None,200)]:
                headers={'Content-Type':'application/json','Cookie':cookie}
                if origin:headers['Origin']=origin
                connection.request('POST','/api/device/connect-configured','{}',headers)
                response=connection.getresponse();body=response.read()
                self.assertEqual(response.status,status)
                self.assertNotIn(b'test-only-private',body)
                self.assertNotIn(b'test@example.invalid',body)
                if status==200:
                    state=json.loads(body)
                    self.assertTrue(state['online'])
                    self.assertFalse(state['armed'])
                    self.assertFalse(state['can_command'])
            self.assertEqual(loader.call_count,1)
            session=next(s for s in devices.sessions.values() if s.kind=='firebase')
            self.assertEqual(session.client.sent,[])
            for path in ('/local_ai.js','/local_panel.html','/firebase-config.local.json','/include/secrets.h'):
                connection.request('GET',path)
                response=connection.getresponse();self.assertEqual(response.status,404);response.read()
        finally:
            connection.close();server.shutdown();server.server_close();worker.join();devices.close();store.close()

if __name__=='__main__':unittest.main()
