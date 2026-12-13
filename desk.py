"""Traffic desk: logged-in pages to log readings from photos and video,
search them, watch for plates, review uncertain readings, and manage users.

Roles: viewer (search, dashboard), officer (+ log readings, review, watch-list,
alerts), admin (+ users, audit log). Every search, export and change is
written to the audit log.
"""
import csv
import io
import os
import tempfile
from functools import wraps

import cv2
import numpy as np
from flask import (Blueprint, Response, abort, current_app, flash, g, redirect, render_template,
                   request, session, url_for)

import storage

bp = Blueprint('desk', __name__, url_prefix='/desk')
ROLE_RANK = {role: i for i, role in enumerate(storage.ROLES)}


def load_user():
    """Set g.user from the session (or None)."""
    g.user = None
    username = session.get('user')
    if username:
        with storage.connect() as db:
            row = db.execute('SELECT username, role FROM users WHERE username = ? AND active = 1',
                             (username,)).fetchone()
        g.user = dict(row) if row else None


def requires(role):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                flash(current_app.jinja_env.globals['_']('Please log in to use the traffic desk.'))
                return redirect(url_for('desk.login', next=request.path))
            if ROLE_RANK[g.user['role']] < ROLE_RANK[role]:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator


@bp.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        name = request.form.get('username', '').strip()
        user = storage.check_password(name, request.form.get('password', ''))
        if user and current_app.config['SECRET_KEY'] == 'change-me-in-production' and not current_app.testing:
            current_app.logger.warning('SECRET_KEY is the development placeholder: anyone can forge desk '
                                       'log-ins. Set SECRET_KEY to a long random value.')
        if user:
            session.clear()
            session['user'] = user['username']
            session.permanent = True
            storage.audit(name, 'login')
            target = request.args.get('next', '')
            return redirect(target if target.startswith('/desk/') else url_for('desk.home'))
        storage.audit(name, 'login-failed', request.remote_addr)
        error = 'Wrong username or password.'
    return render_template('desk/login.html', error=error)


@bp.route('/logout', methods=['POST'])
def logout():
    if g.user:
        storage.audit(g.user['username'], 'logout')
    session.clear()
    return redirect(url_for('index'))


# --- logging readings ------------------------------------------------------------

def _store(plates, source):
    from app import _data_uri
    for plate in plates:
        plate['reading_id'], plate['alerts'] = storage.log_reading(plate, source)
        if plate.get('crop') is not None:
            plate['crop_uri'] = _data_uri(plate['crop'])


@bp.route('/', methods=['GET', 'POST'])
@requires('viewer')
def home():
    import app as pipeline

    plates, result_image, error = None, None, None
    source = request.form.get('source', '').strip() or session.get('source', 'desk')
    if request.method == 'POST':
        if ROLE_RANK[g.user['role']] < ROLE_RANK['officer']:
            abort(403)
        session['source'] = source
        file = request.files.get('media')
        if file is None or not file.filename:
            error = 'Please choose an image to upload.'
        elif (file.mimetype or '').startswith('video/') or file.filename.lower().endswith(('.mp4', '.mov', '.avi', '.mkv')):
            plates = _log_video(file, source)
        else:
            image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                error = 'That file is not a readable image.'
            else:
                plates = pipeline.analyse(image)
                _store(plates, source)
                result_image = pipeline.annotate(image, plates)
        if plates is not None:
            storage.audit(g.user['username'], 'log', f'{source}: {len(plates)} plates')
    return render_template('desk/home.html', plates=plates, result_image=result_image, error=error,
                           source=source, alerts=storage.alerts(), retention=current_app.config['RETENTION_DAYS'])


def _log_video(file, source):
    import video

    suffix = os.path.splitext(file.filename)[1] or '.mp4'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
    try:
        found = video.process(tmp.name, every=2, max_frames=current_app.config['VIDEO_MAX_FRAMES'])
    finally:
        os.unlink(tmp.name)
    plates = []
    for p in found:
        plate = {'text': p['text'], 'region': p['region'], 'vehicle': None, 'alternatives': [],
                 'ocr_confidence': p['confidence'], 'detection_confidence': 1.0, 'uncertain': p['uncertain'],
                 'agreement': p['agreement'], 'frames': p['frames'], 'crop': p['crop']}
        plates.append(plate)
    _store(plates, source)
    return plates


# --- search, dashboard, review ------------------------------------------------------

def _filters():
    return {k: request.args.get(k, '').strip() for k in ('plate', 'source', 'since', 'until', 'status')}


@bp.route('/search')
@requires('viewer')
def search():
    f = _filters()
    rows = storage.search(**f) if any(f.values()) else storage.search(limit=100)
    if any(f.values()):
        storage.audit(g.user['username'], 'search', f)
    return render_template('desk/search.html', rows=rows, f=f, sources=storage.sources())


@bp.route('/search.csv')
@requires('officer')
def export():
    f = _filters()
    rows = storage.search(limit=100000, **f)
    storage.audit(g.user['username'], 'export', f'{len(rows)} rows {f}')
    out = io.StringIO()
    w = csv.writer(out)
    cols = ['time', 'source', 'text', 'reviewed_text', 'status', 'region', 'state', 'vehicle',
            'ocr_confidence', 'uncertain', 'frames', 'reviewed_by']
    w.writerow(cols)
    for r in rows:
        w.writerow([r[c] for c in cols])
    return Response(out.getvalue(), mimetype='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=plate_readings.csv'})


@bp.route('/crop/<int:reading_id>.jpg')
@requires('viewer')
def crop(reading_id):
    row = storage.get_reading(reading_id)
    if not row or not row['crop']:
        abort(404)
    return Response(row['crop'], mimetype='image/jpeg', headers={'Cache-Control': 'private, max-age=300'})


@bp.route('/dashboard')
@requires('viewer')
def dashboard():
    hours = 168 if request.args.get('range') == '7d' else 24
    return render_template('desk/dashboard.html', s=storage.stats(hours), hours=hours)


@bp.route('/review', methods=['GET', 'POST'])
@requires('officer')
def review_queue():
    if request.method == 'POST':
        outcome = request.form['outcome']
        corrected = ''.join(c for c in request.form.get('corrected', '').upper() if c.isalnum())
        if outcome == 'corrected' and not corrected:
            outcome = 'confirmed'
        storage.review(int(request.form['reading_id']), g.user['username'], outcome, corrected)
        return redirect(url_for('desk.review_queue'))
    return render_template('desk/review.html', rows=storage.search(status='uncertain', limit=50))


# --- watch-list and alerts --------------------------------------------------------------

@bp.route('/watch', methods=['GET', 'POST'])
@requires('officer')
def watch():
    if request.method == 'POST':
        if request.form.get('remove'):
            storage.unwatch(int(request.form['remove']), g.user['username'])
        elif request.form.get('alert'):
            storage.handle_alert(int(request.form['alert']), g.user['username'], request.form['outcome'])
        elif request.form.get('plate', '').strip() and request.form.get('reason', '').strip():
            storage.watch(request.form['plate'], request.form['reason'].strip(), g.user['username'])
        return redirect(url_for('desk.watch'))
    return render_template('desk/watch.html', items=storage.watchlist(), alerts=storage.alerts())


# --- administration ----------------------------------------------------------------------

@bp.route('/users', methods=['GET', 'POST'])
@requires('admin')
def users():
    new_key = None
    if request.method == 'POST':
        me = g.user['username']
        if request.form.get('toggle'):
            storage.set_active(int(request.form['toggle']), request.form['active'] == '1', me)
        elif request.form.get('key_for'):
            new_key = (request.form['key_for'], storage.new_api_key(request.form['key_for']))
            storage.audit(me, 'api-key', request.form['key_for'])
        else:
            try:
                storage.add_user(request.form['username'].strip(), request.form['password'], request.form['role'])
                storage.audit(me, 'user-add', f"{request.form['username']} ({request.form['role']})")
            except Exception as exc:   # duplicate name, short password
                flash(str(exc))
    return render_template('desk/users.html', users=storage.users(), roles=storage.ROLES, new_key=new_key)


@bp.route('/audit')
@requires('admin')
def audit():
    return render_template('desk/audit.html', rows=storage.audit_log())
