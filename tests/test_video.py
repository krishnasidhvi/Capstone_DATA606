"""video.py end to end: reading a video file, tracking, voting, the annotated
output and the command line. Videos are generated here; a stand-in detector
finds the white "plate" drawn in each frame, so no model is loaded."""
import csv
import runpy
import sys

import cv2
import numpy as np
import pytest

import storage
import video

W, H = 320, 240


def make_video(path, frames, fps=10):
    """Write a video; frames is a list of plate boxes (x1, y1, x2, y2) or None."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (W, H))
    assert writer.isOpened()
    for box in frames:
        frame = np.zeros((H, W, 3), np.uint8)
        if box:
            x1, y1, x2, y2 = box
            frame[y1:y2, x1:x2] = 255
        writer.write(frame)
    writer.release()
    return str(path)


def moving(n, start=0, y=100):
    """Boxes of a plate moving right by 4 px a frame."""
    return [(20 + 4 * (start + i), y, 100 + 4 * (start + i), y + 30) for i in range(n)]


class FakeDetector:
    """Finds the white box in a frame and 'reads' it with the next text from
    `readings` (one per call that finds a box), all with the given confidence."""

    def __init__(self, readings, confidence=0.9):
        self.readings, self.confidence, self.calls = list(readings), confidence, 0

    def __call__(self, frame):
        ys, xs = np.nonzero(frame[:, :, 0] > 128)
        if len(xs) == 0:
            return []
        text = self.readings[self.calls % len(self.readings)]
        self.calls += 1
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        return [{'box': box, 'text': text, 'ocr_confidence': self.confidence, 'region': 'India',
                 'detection_confidence': 0.9, 'uncertain': False, 'alternatives': [], 'vehicle': None,
                 'crop': frame[box[1]:box[3], box[0]:box[2]].copy()}]


@pytest.fixture
def detector(monkeypatch):
    def use(readings, confidence=0.9):
        fake = FakeDetector(readings, confidence)
        monkeypatch.setattr(video.pipeline, 'analyse', fake)
        return fake
    return use


def test_reads_a_plate_from_a_video_file_and_votes(tmp_path, detector):
    path = make_video(tmp_path / 'clip.avi', moving(10) + [None] * 3, fps=10)
    detector(['KA01AB1234'] * 3 + ['KA01A81234'] + ['KA01AB1234'] * 6)
    seen = []
    plates = video.process(path, on_plate=seen.append)
    assert len(plates) == 1 and seen == plates
    p = plates[0]
    assert p['text'] == 'KA01AB1234' and p['region'] == 'India'
    assert p['frames'] == 10 and p['agreement'] == 0.9 and not p['uncertain']
    assert p['first_frame'] == 0 and p['last_frame'] == 9 and p['seconds'] == 0.0
    assert p['crop'] is not None


def test_every_nth_frame_and_frame_limit(tmp_path, detector):
    path = make_video(tmp_path / 'clip.avi', moving(12))
    fake = detector(['KA01AB1234'])
    plates = video.process(path, every=3)
    assert fake.calls == 4 and plates[0]['frames'] == 4       # frames 0, 3, 6, 9
    fake = detector(['KA01AB1234'])
    video.process(path, max_frames=5)
    assert fake.calls == 5


def test_plates_that_leave_the_view_are_reported_separately(tmp_path, detector):
    # fps 4 -> a plate unseen for more than 4 processed frames has left.
    frames = moving(4) + [None] * 6 + moving(4, y=150)
    path = make_video(tmp_path / 'two.avi', frames, fps=4)
    detector(['KA01AB1234'] * 4 + ['DL3CAB1234'] * 4)
    seen = []
    plates = video.process(path, on_plate=lambda p: seen.append(p['text']))
    assert seen == ['KA01AB1234', 'DL3CAB1234']   # the first was reported as soon as it left
    assert [p['first_frame'] for p in plates] == [0, 10]
    assert plates[1]['seconds'] == 2.5


def test_one_frame_and_unread_plates_are_dropped(tmp_path, detector):
    path = make_video(tmp_path / 'short.avi', moving(1) + [None] * 30, fps=10)
    detector(['KA01AB1234'])
    assert video.process(path) == []
    path = make_video(tmp_path / 'blank.avi', moving(6), fps=10)
    detector([''])
    assert video.process(path) == []


def test_low_confidence_or_disagreement_is_uncertain(tmp_path, detector):
    path = make_video(tmp_path / 'clip.avi', moving(6))
    detector(['KA01AB1234'], confidence=0.3)
    assert video.process(path)[0]['uncertain']
    detector(['KA01AB1234', 'KA02CD5678', 'MH12EF9012'], confidence=0.9)
    assert video.process(path)[0]['uncertain']   # no reading agrees with half the frames


def test_writes_an_annotated_video(tmp_path, detector):
    path = make_video(tmp_path / 'clip.avi', moving(8), fps=10)
    detector(['KA01AB1234'])
    out = tmp_path / 'outlined.mp4'
    video.process(path, every=2, annotated=str(out))
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (H, W)
    # the green box drawn around the plate
    assert (frame[:, :, 1] > 150).sum() > (frame[:, :, 2] > 150).sum()


def test_bad_source_raises(tmp_path):
    with pytest.raises(OSError):
        video.process(str(tmp_path / 'missing.mp4'))


def test_webcam_number_opens_a_camera(monkeypatch):
    opened = []

    class FakeCapture:
        def __init__(self, source):
            opened.append(source)

        def isOpened(self):
            return False

    monkeypatch.setattr(video.cv2, 'VideoCapture', FakeCapture)
    with pytest.raises(OSError):
        video.process('0')
    with pytest.raises(OSError):
        video.process('rtsp://camera/stream')
    assert opened == [0, 'rtsp://camera/stream']


def test_command_line_prints_writes_csv_and_logs(tmp_path, detector, monkeypatch, capsys):
    path = make_video(tmp_path / 'clip.avi', moving(6), fps=10)
    detector(['KA01AB1234'] * 5 + ['KA01AB12B4'], confidence=0.95)
    out = tmp_path / 'plates.csv'
    monkeypatch.setattr(sys, 'argv', ['video.py', path, '--csv', str(out), '--log', '--camera', 'gate-1'])
    video.main()
    printed = capsys.readouterr().out
    assert 'KA01AB1234' in printed and '6 frames, 83% agree' in printed and '1 plates in' in printed
    rows = list(csv.reader(open(out)))
    assert rows[0] == ['seconds', 'text', 'region', 'confidence', 'agreement', 'frames', 'uncertain']
    assert rows[1][1:3] == ['KA01AB1234', 'India'] and rows[1][5] == '6'
    logged = storage.search()
    assert [(r['text'], r['source'], r['frames']) for r in logged] == [('KA01AB1234', 'gate-1', 6)]


def test_command_line_without_log_stores_nothing(tmp_path, detector, monkeypatch, capsys):
    path = make_video(tmp_path / 'clip.avi', moving(4))
    detector(['KA01AB1234'], confidence=0.4)
    monkeypatch.setattr(sys, 'argv', ['video.py', path])
    video.main()
    assert '(uncertain)' in capsys.readouterr().out
    assert storage.search() == []


def test_running_video_py_as_a_program(tmp_path, detector, monkeypatch, capsys):
    # `python video.py ...` goes through the __main__ guard; the stand-in detector is on the shared app module
    path = make_video(tmp_path / 'clip.avi', moving(4))
    detector(['KA01AB1234'], confidence=0.95)
    out = tmp_path / 'plates.csv'
    monkeypatch.setattr(sys, 'argv', ['video.py', path, '--csv', str(out)])
    runpy.run_path(video.__file__, run_name='__main__')
    assert '1 plates in' in capsys.readouterr().out
    assert list(csv.reader(open(out)))[1][1] == 'KA01AB1234'
    assert storage.search() == []

    capsys.readouterr()
    runpy.run_path(video.__file__, run_name='not_main')      # imported, not run: does nothing
    assert capsys.readouterr().out == ''
