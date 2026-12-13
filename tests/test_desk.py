"""The traffic desk: storage, log-in and roles, review, watch-list, API logging."""
import datetime as dt
import io

import cv2
import numpy as np
import pytest

import app as app_module
import i18n
import storage

PASSWORD = 'a-long-test-password'


def reading(text, region='India', uncertain=False, vehicle='car', crop=True):
    return {'text': text, 'region': region, 'vehicle': vehicle, 'ocr_confidence': 0.9,
            'detection_confidence': 0.8, 'uncertain': uncertain,
            'crop': np.full((40, 160, 3), 200, np.uint8) if crop else None}


# --- storage ----------------------------------------------------------------------------

def test_log_and_search_with_wildcards():
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    storage.log_reading(reading('KA02CD5678'), 'gate-2')
    storage.log_reading(reading('DL3CAB1234'), 'gate-1')
    assert {r['text'] for r in storage.search(plate='KA0?')} == {'KA01AB1234', 'KA02CD5678'}
    assert {r['text'] for r in storage.search(plate='*1234')} == {'KA01AB1234', 'DL3CAB1234'}
    assert [r['text'] for r in storage.search(plate='ka02')] == ['KA02CD5678']
    assert {r['text'] for r in storage.search(source='gate-1')} == {'KA01AB1234', 'DL3CAB1234'}
    row = storage.search(plate='KA01')[0]
    assert row['state'] == 'KA' and row['crop'][:2] == b'\xff\xd8'   # a JPEG crop


def test_crops_not_stored_when_disabled(monkeypatch):
    monkeypatch.setattr(storage.config, 'STORE_CROPS', 0)
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    assert storage.search()[0]['crop'] is None


def test_retention_purges_old_readings(monkeypatch):
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=40)).isoformat(timespec='seconds')
    with storage.connect() as db:
        db.execute('UPDATE readings SET time = ?', (old,))
    storage.log_reading(reading('KA02CD5678'), 'gate-1')   # logging purges with the default 30 days
    assert [r['text'] for r in storage.search()] == ['KA02CD5678']


def test_watchlist_raises_alert_and_review_queue():
    storage.watch('ka 01 ab 1234', 'stolen', 'officer1')
    _, alerts = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    assert alerts == [{'plate': 'KA01AB1234', 'reason': 'stolen'}]
    assert len(storage.alerts()) == 1

    rid, _ = storage.log_reading(reading('KA01AB12B4', uncertain=True), 'gate-1')
    assert [r['id'] for r in storage.search(status='uncertain')] == [rid]
    # correcting an uncertain reading to a watched plate raises the alert then
    assert storage.review(rid, 'officer1', 'corrected', 'ka01ab1234') == ['KA01AB1234']
    assert storage.search(status='uncertain') == []
    assert storage.get_reading(rid)['reviewed_text'] == 'KA01AB1234'
    assert len(storage.alerts()) == 2


def test_api_keys_are_stored_hashed():
    storage.add_user('cam', PASSWORD, 'officer')
    key = storage.new_api_key('cam')
    assert storage.user_by_api_key(key)['username'] == 'cam'
    assert storage.user_by_api_key('wrong') is None
    with storage.connect() as db:
        assert db.execute('SELECT api_key FROM users').fetchone()[0] != key


def test_short_passwords_refused():
    with pytest.raises(ValueError):
        storage.add_user('x', 'short', 'viewer')


# --- the desk pages ------------------------------------------------------------------------

@pytest.fixture
def client():
    return app_module.app.test_client()


def login(client, name, role):
    storage.add_user(name, PASSWORD, role)
    res = client.post('/desk/login', data={'username': name, 'password': PASSWORD})
    assert res.status_code == 302


def test_desk_requires_login(client):
    for url in ('/desk/', '/desk/search', '/desk/dashboard', '/desk/review', '/desk/watch', '/desk/users'):
        res = client.get(url)
        assert res.status_code == 302 and '/desk/login' in res.headers['Location'], url


def test_wrong_password_is_refused_and_audited(client):
    storage.add_user('ann', PASSWORD, 'officer')
    res = client.post('/desk/login', data={'username': 'ann', 'password': 'nope-nope-nope'})
    assert res.status_code == 200 and b'Wrong username or password' in res.data
    assert storage.audit_log()[0]['action'] == 'login-failed'


def test_viewer_can_search_but_not_log_or_review(client):
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    login(client, 'vic', 'viewer')
    assert b'KA01AB1234' in client.get('/desk/search?plate=KA01').data
    assert client.get('/desk/dashboard').status_code == 200
    assert client.get('/desk/review').status_code == 403
    assert client.get('/desk/search.csv').status_code == 403
    assert client.get('/desk/users').status_code == 403
    assert client.post('/desk/', data={}).status_code == 403


def test_officer_logs_photo_reviews_and_exports(client, monkeypatch):
    fake = [{'box': [0, 0, 10, 10], 'text': 'KA01AB12B4', 'region': 'India', 'vehicle': 'car', 'alternatives': [],
             'ocr_confidence': 0.5, 'detection_confidence': 0.9, 'uncertain': True,
             'crop': np.full((20, 80, 3), 255, np.uint8)}]
    monkeypatch.setattr(app_module, 'analyse', lambda image: [dict(p) for p in fake])
    login(client, 'olga', 'officer')
    ok, buf = cv2.imencode('.png', np.zeros((50, 50, 3), np.uint8))
    res = client.post('/desk/', data={'source': 'gate-9', 'media': (io.BytesIO(buf.tobytes()), 'a.png')},
                      content_type='multipart/form-data')
    assert res.status_code == 200 and b'KA01AB12B4' in res.data
    rid = storage.search()[0]['id']
    assert client.get(f'/desk/crop/{rid}.jpg').data[:2] == b'\xff\xd8'

    assert b'KA01AB12B4' in client.get('/desk/review').data
    client.post('/desk/review', data={'reading_id': rid, 'outcome': 'corrected', 'corrected': 'KA01AB1234'})
    assert storage.get_reading(rid)['status'] == 'corrected'

    csv = client.get('/desk/search.csv?plate=KA01').data.decode()
    assert csv.splitlines()[0].startswith('time,source,text') and 'KA01AB1234' in csv
    actions = [r['action'] for r in storage.audit_log()]
    assert {'login', 'log', 'review', 'export'} <= set(actions)


def test_admin_adds_users_and_sees_audit(client):
    login(client, 'root', 'admin')
    client.post('/desk/users', data={'username': 'new', 'password': PASSWORD, 'role': 'viewer'})
    assert any(u['username'] == 'new' for u in storage.users())
    res = client.post('/desk/users', data={'key_for': 'new'})
    assert res.status_code == 200
    assert client.get('/desk/audit').status_code == 200


def test_disabled_user_is_logged_out(client):
    login(client, 'dan', 'officer')
    with storage.connect() as db:
        db.execute('UPDATE users SET active = 0')
    assert client.get('/desk/').status_code == 302


def test_csrf_blocks_posts_without_token(client):
    app_module.app.config['WTF_CSRF_ENABLED'] = True
    storage.add_user('eve', PASSWORD, 'officer')
    res = client.post('/desk/login', data={'username': 'eve', 'password': PASSWORD})
    assert res.status_code == 400
    assert client.post('/upload', data={}).status_code == 400
    # the page carries a token the form sends back
    assert b'name="csrf_token"' in client.get('/').data


def test_hindi_interface(client):
    assert i18n.translate('Detect', 'hi') != 'Detect'
    res = client.get('/?lang=hi')
    assert 'lang="hi"' in res.data.decode()
    assert i18n.translate('Detect', 'hi') in client.get('/').data.decode()   # remembered in the session


def test_public_page_rate_limited(client):
    app_module.app.config['RATE_LIMIT_PER_MINUTE'] = 2
    codes = [client.post('/api/detect', data={}).status_code for _ in range(3)]
    assert codes == [400, 400, 429]


# --- API logging ---------------------------------------------------------------------------------

def test_api_key_logs_readings_and_reports_alerts(client, monkeypatch):
    monkeypatch.setattr(app_module, 'analyse', lambda image: [{**reading('KA01AB1234'), 'box': [0, 0, 1, 1],
                                                                'alternatives': []}])
    storage.add_user('cam', PASSWORD, 'officer')
    key = storage.new_api_key('cam')
    storage.watch('KA01AB1234', 'stolen', 'cam')
    ok, buf = cv2.imencode('.png', np.zeros((50, 50, 3), np.uint8))

    def call(headers):
        return client.post('/api/detect', headers=headers, content_type='multipart/form-data',
                           data={'source': 'cam-7', 'input_img': (io.BytesIO(buf.tobytes()), 'a.png')})

    res = call({})                       # no key: answered, nothing stored
    assert res.status_code == 200 and 'alerts' not in res.json['plates'][0] and storage.search() == []
    assert call({'X-API-Key': 'wrong'}).status_code == 401
    res = call({'X-API-Key': key})
    plate = res.json['plates'][0]
    assert plate['alerts'][0]['reason'] == 'stolen' and 'crop' not in plate
    assert storage.search()[0]['source'] == 'cam-7'
