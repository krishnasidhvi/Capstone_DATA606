"""The traffic desk's pages, route by route: log-in and log-out, uploads (photo, video, bad files),
crops, review, the watch-list and alerts, user administration and the audit page."""
import io
import logging
import os

import numpy as np
import pytest

import app as app_module
import storage
import video
from tests.test_desk import PASSWORD, login, reading


@pytest.fixture
def client():
    return app_module.app.test_client()


def actions():
    return [row['action'] for row in storage.audit_log()]


# --- log-in and log-out -----------------------------------------------------------------

def test_login_follows_next_only_inside_the_desk(client):
    storage.add_user('ann', PASSWORD, 'officer')
    res = client.post('/desk/login?next=/desk/review', data={'username': 'ann', 'password': PASSWORD})
    assert res.headers['Location'] == '/desk/review'
    for target in ('https://evil.example/', '//evil.example/desk/', '/upload'):
        res = client.post(f'/desk/login?next={target}', data={'username': 'ann', 'password': PASSWORD})
        assert res.headers['Location'] == '/desk/', target


def test_login_warns_about_the_placeholder_secret_key(client, monkeypatch, caplog):
    storage.add_user('ann', PASSWORD, 'officer')
    monkeypatch.setitem(app_module.app.config, 'SECRET_KEY', 'change-me-in-production')
    monkeypatch.setattr(app_module.app, 'testing', False)
    with caplog.at_level(logging.WARNING):
        client.post('/desk/login', data={'username': 'ann', 'password': PASSWORD})
    assert 'SECRET_KEY is the development placeholder' in caplog.text

    caplog.clear()
    monkeypatch.setitem(app_module.app.config, 'SECRET_KEY', 'a-real-long-random-secret')
    with caplog.at_level(logging.WARNING):
        client.post('/desk/login', data={'username': 'ann', 'password': PASSWORD})
    assert 'SECRET_KEY' not in caplog.text


def test_logout_is_audited_and_ends_the_session(client):
    login(client, 'ann', 'officer')
    res = client.post('/desk/logout')
    assert res.status_code == 302 and res.headers['Location'] == '/'
    assert actions()[0] == 'logout'
    assert client.get('/desk/').status_code == 302          # back to the log-in page

    client.post('/desk/logout')                              # logging out twice audits nothing more
    assert actions().count('logout') == 1


# --- uploads ------------------------------------------------------------------------------

def test_upload_without_a_file_asks_for_one(client):
    login(client, 'ann', 'officer')
    res = client.post('/desk/', data={'source': 'gate-1'}, content_type='multipart/form-data')
    assert res.status_code == 200 and b'Please choose an image to upload.' in res.data
    assert storage.search() == [] and 'log' not in actions()


def test_upload_of_a_non_image_is_refused(client):
    login(client, 'ann', 'officer')
    res = client.post('/desk/', data={'media': (io.BytesIO(b'not an image'), 'notes.png')},
                      content_type='multipart/form-data')
    assert b'That file is not a readable image.' in res.data
    assert storage.search() == [] and 'log' not in actions()


@pytest.mark.parametrize('filename, mimetype', [('clip.mp4', 'video/mp4'), ('CLIP.MOV', 'application/octet-stream'),
                                                ('clip', 'video/webm')])
def test_video_upload_is_read_and_logged(client, monkeypatch, filename, mimetype):
    calls = []

    def fake_process(path, every, max_frames):
        calls.append({'path': path, 'every': every, 'max_frames': max_frames, 'data': open(path, 'rb').read()})
        return [{'text': 'KA01AB1234', 'region': 'India', 'confidence': 0.93, 'uncertain': False,
                 'agreement': 0.8, 'frames': 12, 'crop': np.full((40, 160, 3), 200, np.uint8)},
                {'text': 'KA02CD567', 'region': 'India', 'confidence': 0.41, 'uncertain': True,
                 'agreement': 0.5, 'frames': 3, 'crop': None}]

    monkeypatch.setattr(video, 'process', fake_process)
    monkeypatch.setitem(app_module.app.config, 'VIDEO_MAX_FRAMES', 300)
    login(client, 'ann', 'officer')
    res = client.post('/desk/', data={'source': 'cam-3', 'media': (io.BytesIO(b'video bytes'), filename, mimetype)},
                      content_type='multipart/form-data')
    assert res.status_code == 200 and b'KA01AB1234' in res.data

    [call] = calls
    assert call['data'] == b'video bytes' and call['every'] == 2 and call['max_frames'] == 300
    assert call['path'].endswith(os.path.splitext(filename)[1] or '.mp4')
    assert not os.path.exists(call['path'])                  # the temporary copy is removed

    rows = {r['text']: r for r in storage.search()}
    assert set(rows) == {'KA01AB1234', 'KA02CD567'}
    assert rows['KA01AB1234']['source'] == 'cam-3' and rows['KA01AB1234']['frames'] == 12
    assert rows['KA01AB1234']['crop'][:2] == b'\xff\xd8' and rows['KA02CD567']['crop'] is None
    assert rows['KA02CD567']['uncertain'] == 1
    assert storage.audit_log()[0]['detail'] == 'cam-3: 2 plates'


def test_video_temp_file_is_removed_even_when_reading_fails(client, monkeypatch):
    seen = []

    def broken(path, **kwargs):
        seen.append(path)
        raise RuntimeError('cannot open video')

    monkeypatch.setattr(video, 'process', broken)
    app_module.app.config['PROPAGATE_EXCEPTIONS'] = True
    try:
        login(client, 'ann', 'officer')
        with pytest.raises(RuntimeError):
            client.post('/desk/', data={'media': (io.BytesIO(b'x'), 'clip.mkv')}, content_type='multipart/form-data')
    finally:
        app_module.app.config['PROPAGATE_EXCEPTIONS'] = None
    assert seen and not os.path.exists(seen[0])


# --- crops and review -------------------------------------------------------------------------

def test_crop_is_404_when_missing(client):
    login(client, 'vic', 'viewer')
    no_crop, _ = storage.log_reading(reading('KA01AB1234', crop=False), 'gate-1')
    assert client.get(f'/desk/crop/{no_crop}.jpg').status_code == 404
    assert client.get('/desk/crop/9999.jpg').status_code == 404
    with_crop, _ = storage.log_reading(reading('KA02CD5678'), 'gate-1')
    res = client.get(f'/desk/crop/{with_crop}.jpg')
    assert res.status_code == 200 and res.mimetype == 'image/jpeg'


def test_review_correction_left_blank_counts_as_confirmed(client):
    login(client, 'ann', 'officer')
    rid, _ = storage.log_reading(reading('KA01AB12B4', uncertain=True), 'gate-1')
    res = client.post('/desk/review', data={'reading_id': rid, 'outcome': 'corrected', 'corrected': ' -- '})
    assert res.status_code == 302
    row = storage.get_reading(rid)
    assert row['status'] == 'confirmed' and row['reviewed_text'] is None and row['reviewed_by'] == 'ann'


def test_review_rejects_and_cleans_the_correction(client):
    login(client, 'ann', 'officer')
    rid, _ = storage.log_reading(reading('KA01AB12B4', uncertain=True), 'gate-1')
    client.post('/desk/review', data={'reading_id': rid, 'outcome': 'corrected', 'corrected': 'ka 01-ab 1234'})
    assert storage.get_reading(rid)['reviewed_text'] == 'KA01AB1234'
    rid2, _ = storage.log_reading(reading('XX', uncertain=True), 'gate-1')
    client.post('/desk/review', data={'reading_id': rid2, 'outcome': 'rejected'})
    assert storage.get_reading(rid2)['status'] == 'rejected'
    assert b'KA01AB12B4' not in client.get('/desk/review').data   # reviewed readings leave the queue


# --- watch-list and alerts ----------------------------------------------------------------------

def test_watchlist_add_alert_handle_and_remove(client):
    login(client, 'ann', 'officer')
    assert client.get('/desk/watch').status_code == 200

    # a plate and a reason are both needed
    client.post('/desk/watch', data={'plate': 'KA01AB1234', 'reason': '  '})
    client.post('/desk/watch', data={'plate': ' ', 'reason': 'stolen'})
    assert storage.watchlist() == []

    res = client.post('/desk/watch', data={'plate': 'ka 01 ab 1234', 'reason': ' stolen '})
    assert res.status_code == 302 and res.headers['Location'] == '/desk/watch'
    [item] = storage.watchlist()
    assert (item['plate'], item['reason'], item['added_by']) == ('KA01AB1234', 'stolen', 'ann')

    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    [alert] = storage.alerts()
    page = client.get('/desk/watch').data
    assert b'KA01AB1234' in page and b'stolen' in page

    client.post('/desk/watch', data={'alert': alert['id'], 'outcome': 'stopped'})
    assert storage.alerts() == []
    [handled] = storage.alerts(open_only=False)
    assert (handled['handled_by'], handled['outcome']) == ('ann', 'stopped')

    client.post('/desk/watch', data={'remove': item['id']})
    assert storage.watchlist() == []
    assert {'watch-add', 'alert', 'watch-remove'} <= set(actions())


def test_viewer_cannot_change_the_watchlist(client):
    login(client, 'vic', 'viewer')
    assert client.post('/desk/watch', data={'plate': 'KA01AB1234', 'reason': 'stolen'}).status_code == 403
    assert storage.watchlist() == []


# --- users and audit ----------------------------------------------------------------------------

def test_admin_disables_and_reenables_a_user(client):
    login(client, 'root', 'admin')
    storage.add_user('olga', PASSWORD, 'officer')
    olga = next(u for u in storage.users() if u['username'] == 'olga')

    client.post('/desk/users', data={'toggle': olga['id'], 'active': '0'})
    assert storage.check_password('olga', PASSWORD) is None
    client.post('/desk/users', data={'toggle': olga['id'], 'active': '1'})
    assert storage.check_password('olga', PASSWORD)['username'] == 'olga'
    assert actions()[:2] == ['user-active', 'user-disabled']


@pytest.mark.parametrize('form, message', [
    ({'username': 'root', 'password': PASSWORD, 'role': 'viewer'}, b'UNIQUE'),
    ({'username': 'shorty', 'password': 'short', 'role': 'viewer'}, b'at least 10 characters'),
    ({'username': 'boss', 'password': PASSWORD, 'role': 'superuser'}, b'role must be one of'),
])
def test_bad_new_users_are_refused_with_a_message(client, form, message):
    login(client, 'root', 'admin')
    res = client.post('/desk/users', data=form, follow_redirects=True)
    assert res.status_code == 200 and message in res.data
    assert [u['username'] for u in storage.users()] == ['root']
    assert 'user-add' not in actions()


def test_audit_page_lists_actions_for_admins_only(client):
    login(client, 'root', 'admin')
    storage.audit('someone', 'watch-add', 'KA01AB1234: stolen')
    page = client.get('/desk/audit').data
    assert b'watch-add' in page and b'KA01AB1234: stolen' in page

    client.post('/desk/logout')
    login(client, 'ann', 'officer')
    assert client.get('/desk/audit').status_code == 403


# --- opening the pages (GET) --------------------------------------------------------------------

def test_login_page_shows_the_form(client):
    page = client.get('/desk/login').data.decode()
    assert 'name="username"' in page and 'type="password"' in page
    assert storage.audit_log() == []                         # opening the page is not a log-in attempt


def test_home_page_offers_upload_to_officers_only(client):
    storage.watch('KA01AB1234', 'stolen', 'ann')
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    login(client, 'ann', 'officer')
    page = client.get('/desk/').data.decode()
    assert 'name="media"' in page                            # the upload form
    assert 'KA01AB1234' in page and 'stolen' in page        # open watch-list alerts are shown
    assert 'Readings are deleted after 30 days' in page
    assert 'log' not in actions()                            # nothing logged by opening it

    client.post('/desk/logout')
    login(client, 'vic', 'viewer')
    page = client.get('/desk/').data.decode()
    assert 'name="media"' not in page and 'KA01AB1234' in page


def test_search_without_filters_lists_the_latest_100_and_is_not_audited(client):
    for n in range(101):
        rid, _ = storage.log_reading(reading(f'KA01AB{n:04d}'), 'gate-1')
    login(client, 'vic', 'viewer')
    page = client.get('/desk/search').data.decode()
    assert 'KA01AB0100' in page and 'KA01AB0001' in page
    assert 'KA01AB0000' not in page                          # the oldest of 101 is left off
    assert 'search' not in actions()
    client.get('/desk/search?plate=KA01AB0000')
    assert actions()[0] == 'search'                          # a filtered search is audited


def test_users_page_lists_accounts_for_admins(client):
    login(client, 'root', 'admin')
    storage.add_user('olga', PASSWORD, 'officer')
    page = client.get('/desk/users').data.decode()
    assert 'olga' in page and 'root' in page and 'New API key' in page and 'Add user' in page
    assert 'class="notice"' not in page                      # no error message
    assert actions() == ['login']                            # opening it changes nothing
