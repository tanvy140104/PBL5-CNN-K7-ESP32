"""Load the existing ESP Firebase login locally, never return it to the browser."""
import json,re
from pathlib import Path
from urllib.parse import urlparse
from device_service import DeviceError,load_firebase_config


def load_configured_login(web_path):
    web=Path(web_path)
    try:
        header=(web.parent/'include/secrets.h').read_text(encoding='utf-8-sig')
        firmware=(web.parent/'src/main.cpp').read_text(encoding='utf-8-sig')
    except OSError:
        raise DeviceError('Không đọc được cấu hình ESP. Bạn có thể đăng nhập bằng tài khoản Firebase bên dưới.') from None
    def value(name):
        pattern=r'^\s*#define\s+'+re.escape(name)+r'\s+("(?:\\.|[^"\\\r\n])*")'
        for source in (header,firmware):
            match=re.search(pattern,source,re.M)
            if match:
                try:return json.loads(match.group(1))
                except (ValueError,TypeError):break
        raise DeviceError('Cấu hình Firebase của ESP thiếu hoặc không đọc được. Kiểm tra include/secrets.h.')
    config=load_firebase_config(web)
    if value('FIREBASE_API_KEY')!=config['apiKey'] or value('FIREBASE_HOST').rstrip('/')!=urlparse(config['databaseURL']).netloc:
        raise DeviceError('ESP và web đang cấu hình khác dự án Firebase. Cần sửa cấu hình trước khi kết nối.')
    email,password=value('FIREBASE_USER_EMAIL'),value('FIREBASE_USER_PASSWORD')
    if '@' not in email or len(password)<6:
        raise DeviceError('Chưa có tài khoản Firebase hợp lệ trong cấu hình ESP.')
    return {'mode':'firebase','email':email,'password':password}
