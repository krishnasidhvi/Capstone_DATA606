"""Reading log, watch-list, alerts, users and audit trail (SQLite).

Only the traffic desk (logged-in users), video.py --log and API calls with an
API key store anything; the public upload page keeps nothing. Readings older
than RETENTION_DAYS are deleted automatically.

    python storage.py add-user NAME --role admin|officer|viewer
    python storage.py purge          # apply the retention period now
"""
import argparse
import datetime as dt
import getpass
import hashlib
import os
import secrets
import sqlite3
from contextlib import contextmanager

import cv2

import config
from plate_formats import INDIAN_PATTERN

ROLES = ('viewer', 'officer', 'admin')   # each role can do everything the previous one can

SCHEMA = '''
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY,
    time TEXT NOT NULL,                 -- UTC, ISO 8601
    source TEXT NOT NULL,               -- camera or uploader name
    text TEXT NOT NULL,
    region TEXT, state TEXT, vehicle TEXT,
    ocr_confidence REAL, detection_confidence REAL, agreement REAL, frames INTEGER,
    uncertain INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'auto',   -- auto, confirmed, corrected, rejected
    reviewed_text TEXT, reviewed_by TEXT, reviewed_at TEXT,
    crop BLOB
);
CREATE INDEX IF NOT EXISTS readings_text ON readings(text);
CREATE INDEX IF NOT EXISTS readings_time ON readings(time);
CREATE TABLE IF NOT EXISTS watchlist (
    id INTEGER PRIMARY KEY, plate TEXT UNIQUE NOT NULL, reason TEXT NOT NULL,
    added_by TEXT NOT NULL, added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, reading_id INTEGER NOT NULL, plate TEXT NOT NULL, reason TEXT NOT NULL,
    time TEXT NOT NULL, handled_by TEXT, handled_at TEXT, outcome TEXT
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
    role TEXT NOT NULL, api_key TEXT UNIQUE, created TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, time TEXT NOT NULL, username TEXT, action TEXT NOT NULL, detail TEXT
);
'''


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def _path():
    return os.environ.get('DATABASE_PATH', config.DATABASE_PATH)


@contextmanager
def connect():
    path = _path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    try:
        yield db
        db.commit()
    finally:
        db.close()


def audit(username, action, detail=''):
    with connect() as db:
        db.execute('INSERT INTO audit (time, username, action, detail) VALUES (?, ?, ?, ?)',
                   (now(), username, action, str(detail)[:500]))


# --- readings --------------------------------------------------------------------

def _crop_bytes(crop):
    if crop is None or not config.STORE_CROPS:
        return None
    h, w = crop.shape[:2]
    if w > 320:
        crop = cv2.resize(crop, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def log_reading(plate, source):
    """Store one reading (an analyse() or video.py result). Returns
    (reading id, list of watch-list alerts raised)."""
    text = plate.get('text') or ''
    state = text[:2] if plate.get('region') == 'India' and INDIAN_PATTERN.match(text) and text[:2].isalpha() else None
    with connect() as db:
        cur = db.execute(
            'INSERT INTO readings (time, source, text, region, state, vehicle, ocr_confidence, '
            'detection_confidence, agreement, frames, uncertain, crop) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (now(), source, text, plate.get('region'), state, plate.get('vehicle'),
             plate.get('ocr_confidence', plate.get('confidence')), plate.get('detection_confidence'),
             plate.get('agreement'), plate.get('frames', 1), int(bool(plate.get('uncertain'))),
             _crop_bytes(plate.get('crop'))))
        reading_id = cur.lastrowid
        alerts = []
        for row in db.execute('SELECT plate, reason FROM watchlist WHERE plate = ?', (text,)):
            db.execute('INSERT INTO alerts (reading_id, plate, reason, time) VALUES (?, ?, ?, ?)',
                       (reading_id, row['plate'], row['reason'], now()))
            alerts.append({'plate': row['plate'], 'reason': row['reason']})
    purge()
    return reading_id, alerts


def purge(days=None):
    """Delete readings and alerts older than the retention period."""
    days = config.RETENTION_DAYS if days is None else days
    if not days:
        return 0
    cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat(timespec='seconds')
    with connect() as db:
        n = db.execute('DELETE FROM readings WHERE time < ?', (cutoff,)).rowcount
        db.execute('DELETE FROM alerts WHERE time < ?', (cutoff,))
    return n


def search(plate='', source='', since='', until='', status='', limit=500):
    """Readings matching the filters, newest first. `plate` matches anywhere
    in the reading or its reviewed correction; '*' and '?' are wildcards."""
    where, args = [], []
    if plate:
        pattern = '%' + plate.upper().replace('*', '%').replace('?', '_') + '%'
        where.append('(text LIKE ? OR reviewed_text LIKE ?)')
        args += [pattern, pattern]
    if source:
        where.append('source = ?')
        args.append(source)
    if since:
        where.append('time >= ?')
        args.append(since)
    if until:
        where.append('time <= ?')
        args.append(until)
    if status == 'uncertain':
        where.append("uncertain = 1 AND status = 'auto'")
    elif status:
        where.append('status = ?')
        args.append(status)
    sql = 'SELECT * FROM readings' + (' WHERE ' + ' AND '.join(where) if where else '') + ' ORDER BY time DESC, id DESC LIMIT ?'
    with connect() as db:
        return [dict(r) for r in db.execute(sql, args + [limit])]


def get_reading(reading_id):
    with connect() as db:
        row = db.execute('SELECT * FROM readings WHERE id = ?', (reading_id,)).fetchone()
        return dict(row) if row else None


def review(reading_id, username, outcome, corrected=''):
    """A person checks a reading: outcome is confirmed, corrected or rejected."""
    assert outcome in ('confirmed', 'corrected', 'rejected')
    with connect() as db:
        db.execute('UPDATE readings SET status = ?, reviewed_text = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ?',
                   (outcome, corrected.upper() if outcome == 'corrected' else None, username, now(), reading_id))
        alerts = []
        if outcome == 'corrected' and corrected:
            for row in db.execute('SELECT plate, reason FROM watchlist WHERE plate = ?', (corrected.upper(),)):
                db.execute('INSERT INTO alerts (reading_id, plate, reason, time) VALUES (?, ?, ?, ?)',
                           (reading_id, row['plate'], row['reason'], now()))
                alerts.append(row['plate'])
    audit(username, 'review', f'reading {reading_id}: {outcome} {corrected}'.strip())
    return alerts


def sources():
    with connect() as db:
        return [r[0] for r in db.execute('SELECT DISTINCT source FROM readings ORDER BY source')]


def stats(hours=24):
    """Counts for the dashboard over the last `hours`."""
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)).isoformat(timespec='seconds')
    with connect() as db:
        def rows(sql):
            return [tuple(r) for r in db.execute(sql, (since,))]
        return {
            'total': db.execute('SELECT COUNT(*) FROM readings WHERE time >= ?', (since,)).fetchone()[0],
            'uncertain': db.execute('SELECT COUNT(*) FROM readings WHERE time >= ? AND uncertain = 1',
                                    (since,)).fetchone()[0],
            'to_review': db.execute("SELECT COUNT(*) FROM readings WHERE uncertain = 1 AND status = 'auto'").fetchone()[0],
            'open_alerts': db.execute('SELECT COUNT(*) FROM alerts WHERE handled_at IS NULL').fetchone()[0],
            # per hour for a day, per day for longer ranges (UTC)
            'by_hour': [(f'{h[11:13]}:00' if hours <= 48 else h, n) for h, n in rows(
                f"SELECT substr(time, 1, {13 if hours <= 48 else 10}) AS h, COUNT(*) FROM readings "
                "WHERE time >= ? GROUP BY h ORDER BY h")],
            'by_state': rows('SELECT state, COUNT(*) AS n FROM readings WHERE time >= ? AND state IS NOT NULL '
                             'GROUP BY state ORDER BY n DESC LIMIT 12'),
            'by_vehicle': rows("SELECT COALESCE(vehicle, 'unknown') AS v, COUNT(*) AS n FROM readings "
                               'WHERE time >= ? GROUP BY v ORDER BY n DESC'),
            'by_source': rows('SELECT source, COUNT(*) AS n FROM readings WHERE time >= ? GROUP BY source ORDER BY n DESC'),
        }


# --- watch-list and alerts ---------------------------------------------------------

def watchlist():
    with connect() as db:
        return [dict(r) for r in db.execute('SELECT * FROM watchlist ORDER BY added_at DESC')]


def watch(plate, reason, username):
    plate = ''.join(c for c in plate.upper() if c.isalnum())
    with connect() as db:
        db.execute('INSERT OR REPLACE INTO watchlist (plate, reason, added_by, added_at) VALUES (?, ?, ?, ?)',
                   (plate, reason, username, now()))
    audit(username, 'watch-add', f'{plate}: {reason}')
    return plate


def unwatch(watch_id, username):
    with connect() as db:
        row = db.execute('SELECT plate FROM watchlist WHERE id = ?', (watch_id,)).fetchone()
        db.execute('DELETE FROM watchlist WHERE id = ?', (watch_id,))
    audit(username, 'watch-remove', row['plate'] if row else watch_id)


def alerts(open_only=True):
    sql = ('SELECT alerts.*, readings.source, readings.uncertain, readings.text AS read_as, readings.time AS seen '
           'FROM alerts JOIN readings ON readings.id = alerts.reading_id')
    if open_only:
        sql += ' WHERE alerts.handled_at IS NULL'
    with connect() as db:
        return [dict(r) for r in db.execute(sql + ' ORDER BY alerts.time DESC LIMIT 200')]


def handle_alert(alert_id, username, outcome):
    with connect() as db:
        db.execute('UPDATE alerts SET handled_by = ?, handled_at = ?, outcome = ? WHERE id = ?',
                   (username, now(), outcome, alert_id))
    audit(username, 'alert', f'{alert_id}: {outcome}')


# --- users -----------------------------------------------------------------------------

def add_user(username, password, role='officer'):
    from werkzeug.security import generate_password_hash

    if role not in ROLES:
        raise ValueError(f'role must be one of {ROLES}')
    if len(password) < 10:
        raise ValueError('password must be at least 10 characters')
    with connect() as db:
        db.execute('INSERT INTO users (username, password_hash, role, created) VALUES (?, ?, ?, ?)',
                   (username, generate_password_hash(password), role, now()))


def check_password(username, password):
    from werkzeug.security import check_password_hash

    with connect() as db:
        row = db.execute('SELECT * FROM users WHERE username = ? AND active = 1', (username,)).fetchone()
    return dict(row) if row and check_password_hash(row['password_hash'], password) else None


def _key_hash(key):
    # Keys are random 192-bit tokens, so a plain SHA-256 is enough; only the hash is stored.
    return hashlib.sha256(key.encode()).hexdigest()


def user_by_api_key(key):
    if not key:
        return None
    with connect() as db:
        row = db.execute('SELECT * FROM users WHERE api_key = ? AND active = 1', (_key_hash(key),)).fetchone()
    return dict(row) if row else None


def new_api_key(username):
    """Make a new API key for the user (replacing any old one). It is shown once."""
    key = secrets.token_urlsafe(24)
    with connect() as db:
        db.execute('UPDATE users SET api_key = ? WHERE username = ?', (_key_hash(key), username))
    return key


def users():
    with connect() as db:
        return [dict(r) for r in db.execute('SELECT id, username, role, created, active, api_key IS NOT NULL AS has_key '
                                            'FROM users ORDER BY username')]


def set_active(user_id, active, by):
    with connect() as db:
        db.execute('UPDATE users SET active = ? WHERE id = ?', (int(active), user_id))
    audit(by, 'user-active' if active else 'user-disabled', user_id)


def audit_log(limit=300):
    with connect() as db:
        return [dict(r) for r in db.execute('SELECT * FROM audit ORDER BY id DESC LIMIT ?', (limit,))]


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    add = sub.add_parser('add-user', help='create a traffic-desk account')
    add.add_argument('username')
    add.add_argument('--role', default='officer', choices=ROLES)
    sub.add_parser('purge', help='delete readings older than RETENTION_DAYS')
    args = parser.parse_args()
    if args.command == 'add-user':
        password = getpass.getpass('Password (10+ characters): ')
        add_user(args.username, password, args.role)
        audit('cli', 'user-add', f'{args.username} ({args.role})')
        print(f'Created {args.role} {args.username} in {_path()}')
    else:
        print(f'Deleted {purge()} readings older than {config.RETENTION_DAYS} days')


if __name__ == '__main__':
    main()
