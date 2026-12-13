"""storage.py on its own: crops, retention, search filters, the dashboard counts, alerts, API keys,
the audit trail and the command line."""
import datetime as dt
import runpy
import sys

import cv2
import numpy as np
import pytest

import storage
from tests.test_desk import PASSWORD, reading


def ago(**kwargs):
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(**kwargs)).isoformat(timespec='seconds')


def set_time(reading_id, when):
    with storage.connect() as db:
        db.execute('UPDATE readings SET time = ? WHERE id = ?', (when, reading_id))


# --- readings ---------------------------------------------------------------------------

def test_database_folder_is_created(tmp_path, monkeypatch):
    path = tmp_path / 'new' / 'folder' / 'plates.db'
    monkeypatch.setenv('DATABASE_PATH', str(path))
    storage.audit('ann', 'login')
    assert path.exists() and storage.audit_log()[0]['action'] == 'login'


def test_wide_crops_are_shrunk_to_320_pixels():
    wide = reading('KA01AB1234')
    wide['crop'] = np.full((100, 800, 3), 200, np.uint8)
    rid, _ = storage.log_reading(wide, 'gate-1')
    crop = cv2.imdecode(np.frombuffer(storage.get_reading(rid)['crop'], np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[:2] == (40, 320)

    narrow, _ = storage.log_reading(reading('KA02CD5678'), 'gate-1')   # 160 px wide: kept as it is
    crop = cv2.imdecode(np.frombuffer(storage.get_reading(narrow)['crop'], np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[:2] == (40, 160)


def test_reading_fields_and_state():
    rid, alerts = storage.log_reading({'text': 'TS09EA1234', 'region': 'India', 'confidence': 0.7,
                                       'agreement': 0.75, 'frames': 8, 'uncertain': True}, 'cam-1')
    row = storage.get_reading(rid)
    assert alerts == []
    assert (row['state'], row['ocr_confidence'], row['agreement'], row['frames'], row['uncertain']) == \
        ('TS', 0.7, 0.75, 8, 1)
    assert row['crop'] is None and row['status'] == 'auto'
    # only Indian plates in the Indian format get a state
    other, _ = storage.log_reading(reading('KA01AB1234', region='Other'), 'cam-1')
    bad, _ = storage.log_reading(reading('KA1', region='India'), 'cam-1')
    empty, _ = storage.log_reading({'region': 'India'}, 'cam-1')
    assert [storage.get_reading(i)['state'] for i in (other, bad, empty)] == [None, None, None]
    assert storage.get_reading(empty)['text'] == '' and storage.get_reading(empty)['frames'] == 1
    assert storage.get_reading(9999) is None


def test_purge_keeps_recent_readings_and_drops_old_alerts(monkeypatch):
    storage.watch('KA01AB1234', 'stolen', 'ann')
    old, _ = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    new, _ = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    set_time(old, ago(days=10))
    with storage.connect() as db:
        db.execute('UPDATE alerts SET time = ? WHERE reading_id = ?', (ago(days=10), old))

    assert storage.purge(days=20) == 0
    assert storage.purge(days=5) == 1
    assert [r['id'] for r in storage.search()] == [new]
    with storage.connect() as db:                                  # the old alert row itself is gone
        assert [r[0] for r in db.execute('SELECT reading_id FROM alerts')] == [new]


def test_purge_does_nothing_when_retention_is_off(monkeypatch):
    rid, _ = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    set_time(rid, ago(days=4000))
    assert storage.purge(days=0) == 0
    monkeypatch.setattr(storage.config, 'RETENTION_DAYS', 0)
    storage.log_reading(reading('KA02CD5678'), 'gate-1')         # logging purges, but keeps everything
    assert len(storage.search()) == 2


# --- search ---------------------------------------------------------------------------------

def test_search_by_time_status_limit_and_correction():
    a, _ = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    b, _ = storage.log_reading(reading('KA02CD5678', uncertain=True), 'gate-1')
    c, _ = storage.log_reading(reading('KA03EF9012', uncertain=True), 'gate-2')
    set_time(a, '2026-01-01T08:00:00+00:00')
    set_time(b, '2026-01-02T08:00:00+00:00')
    set_time(c, '2026-01-03T08:00:00+00:00')

    def ids(**filters):
        return [r['id'] for r in storage.search(**filters)]

    assert ids() == [c, b, a]                                     # newest first
    assert ids(since='2026-01-02') == [c, b]
    assert ids(until='2026-01-02T23:59') == [b, a]
    assert ids(since='2026-01-02', until='2026-01-02T23:59') == [b]
    assert ids(limit=1) == [c]
    assert ids(status='uncertain') == [c, b]

    storage.review(b, 'ann', 'corrected', 'KA02CD5679')
    storage.review(c, 'ann', 'rejected')
    assert ids(status='uncertain') == []                          # reviewed readings leave the queue
    assert ids(status='corrected') == [b] and ids(status='rejected') == [c]
    assert ids(plate='CD5679') == [b]                             # found by its correction too
    assert ids(plate='KA0?', source='gate-2') == [c]


def test_sources_are_listed_once_each():
    for source in ('gate-2', 'gate-1', 'gate-2'):
        storage.log_reading(reading('KA01AB1234'), source)
    assert storage.sources() == ['gate-1', 'gate-2']


# --- dashboard -----------------------------------------------------------------------------

def test_stats_count_the_last_day_by_hour():
    storage.watch('KA01AB1234', 'stolen', 'ann')
    storage.log_reading(reading('KA01AB1234', vehicle='car'), 'gate-1')
    storage.log_reading(reading('KA02CD5678', uncertain=True, vehicle=None), 'gate-1')
    storage.log_reading(reading('TS09EA1234', vehicle='truck'), 'gate-2')
    storage.log_reading(reading('ABC123', region='Other', vehicle='car'), 'gate-2')
    old, _ = storage.log_reading(reading('DL3CAB1234', uncertain=True), 'gate-3')
    set_time(old, ago(days=3))

    s = storage.stats()
    assert (s['total'], s['uncertain'], s['to_review'], s['open_alerts']) == (4, 1, 2, 1)
    assert s['by_state'] == [('KA', 2), ('TS', 1)]
    assert dict(s['by_vehicle']) == {'car': 2, 'truck': 1, 'unknown': 1}
    assert dict(s['by_source']) == {'gate-1': 2, 'gate-2': 2}
    hour = dt.datetime.now(dt.timezone.utc).strftime('%H:00')
    assert hour in dict(s['by_hour']) and sum(n for _, n in s['by_hour']) == 4   # 'HH:00' buckets


def test_stats_count_a_week_by_day():
    storage.log_reading(reading('KA01AB1234'), 'gate-1')
    old, _ = storage.log_reading(reading('DL3CAB1234'), 'gate-3')
    set_time(old, ago(days=3))
    s = storage.stats(hours=168)
    assert s['total'] == 2 and dict(s['by_source']) == {'gate-1': 1, 'gate-3': 1}
    assert [h for h, _ in s['by_hour']] == [ago(days=3)[:10], ago()[:10]]   # days, not hours


# --- alerts, users and audit ---------------------------------------------------------------

def test_watching_a_plate_again_replaces_the_reason():
    storage.watch('KA01AB1234', 'stolen', 'ann')
    storage.watch('ka-01-ab-1234', 'unpaid fines', 'bob')
    [item] = storage.watchlist()
    assert (item['plate'], item['reason'], item['added_by']) == ('KA01AB1234', 'unpaid fines', 'bob')


def test_unwatching_an_unknown_entry_is_audited():
    storage.unwatch(42, 'ann')
    assert storage.audit_log()[0]['detail'] == '42'


def test_api_keys_need_an_active_user_and_a_real_key():
    storage.add_user('cam', PASSWORD, 'officer')
    first = storage.new_api_key('cam')
    second = storage.new_api_key('cam')
    assert storage.user_by_api_key(first) is None                # a new key replaces the old one
    assert storage.user_by_api_key(second)['username'] == 'cam'
    assert storage.user_by_api_key('') is None and storage.user_by_api_key(None) is None
    assert storage.users()[0]['has_key'] == 1

    cam = storage.users()[0]['id']
    storage.set_active(cam, False, 'root')
    assert storage.user_by_api_key(second) is None
    assert storage.users()[0]['active'] == 0
    assert storage.audit_log()[0]['action'] == 'user-disabled'


def test_passwords_and_roles_are_checked():
    storage.add_user('ann', PASSWORD, 'viewer')
    assert storage.check_password('ann', PASSWORD)['role'] == 'viewer'
    assert storage.check_password('ann', PASSWORD + 'x') is None
    assert storage.check_password('nobody', PASSWORD) is None
    with pytest.raises(ValueError, match='role must be one of'):
        storage.add_user('bob', PASSWORD, 'superuser')


def test_audit_detail_is_cut_to_500_characters_and_log_is_newest_first():
    storage.audit('ann', 'first', 'x' * 2000)
    storage.audit('ann', 'second', 12345)
    log = storage.audit_log()
    assert [r['action'] for r in log] == ['second', 'first']
    assert log[0]['detail'] == '12345' and len(log[1]['detail']) == 500
    assert len(storage.audit_log(limit=1)) == 1


# --- command line -------------------------------------------------------------------------

def test_cli_adds_a_user(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['storage.py', 'add-user', 'chief', '--role', 'admin'])
    monkeypatch.setattr(storage.getpass, 'getpass', lambda prompt: PASSWORD)
    storage.main()
    assert 'Created admin chief' in capsys.readouterr().out
    assert storage.check_password('chief', PASSWORD)['role'] == 'admin'
    assert (storage.audit_log()[0]['username'], storage.audit_log()[0]['action']) == ('cli', 'user-add')


def test_cli_purges_old_readings(monkeypatch, capsys):
    rid, _ = storage.log_reading(reading('KA01AB1234'), 'gate-1')
    set_time(rid, ago(days=400))
    storage.log_reading(reading('KA02CD5678'), 'gate-1')          # also purges, so make another old one
    rid, _ = storage.log_reading(reading('KA03EF9012'), 'gate-1')
    set_time(rid, ago(days=400))
    monkeypatch.setattr(sys, 'argv', ['storage.py', 'purge'])
    runpy.run_module('storage', run_name='__main__')
    assert capsys.readouterr().out.startswith('Deleted 1 readings older than')
    assert [r['text'] for r in storage.search()] == ['KA02CD5678']


def test_cli_needs_a_command(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['storage.py'])
    with pytest.raises(SystemExit):
        storage.main()
