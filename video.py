"""Read number plates from video: a file, a webcam or a camera stream (RTSP).

    python video.py traffic.mp4 [--every 2] [--csv plates.csv] [--annotated out.mp4]
    python video.py rtsp://user:pass@camera/stream --camera gate-1 --log

Each plate is followed from frame to frame (matched by overlap with where it
was last seen) and read in every processed frame. When the plate leaves the
view, its readings are combined: a character-by-character vote weighted by
reading confidence. Several blurry views of the same plate usually agree on
more characters than any single view, so the combined reading is more often
right than one frame's.
"""
import argparse
import csv
import time
from collections import Counter, defaultdict

import cv2

import app as pipeline
from plate_formats import INDIAN_PATTERN


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def vote(readings):
    """Combine readings of one plate: [(text, confidence, region)] ->
    (text, confidence, region, agreement). Picks the most supported length,
    then the most supported character in each position (weights: confidence).
    Agreement is the share of readings equal to the result."""
    readings = [r for r in readings if r[0]]
    if not readings:
        return '', 0.0, None, 0.0
    weight_by_length = defaultdict(float)
    for text, conf, _ in readings:
        weight_by_length[len(text)] += conf + 1e-3
    length = max(weight_by_length, key=weight_by_length.get)
    same = [r for r in readings if len(r[0]) == length]
    text = ''
    for i in range(length):
        scores = defaultdict(float)
        for t, conf, _ in same:
            scores[t[i]] += conf + 1e-3
        text += max(scores, key=scores.get)
    # If the vote mixed two readings into an impossible Indian plate, keep the best whole reading.
    best = max(readings, key=lambda r: r[1])
    if INDIAN_PATTERN.match(best[0]) and not INDIAN_PATTERN.match(text):
        text = best[0]
    matching = [r for r in readings if r[0] == text]
    confidence = max((r[1] for r in matching), default=0.0)
    region = Counter(r[2] for r in readings if r[2]).most_common(1)
    return text, confidence, region[0][0] if region else None, len(matching) / len(readings)


class PlateTracker:
    """Follows plates across frames and gathers their readings."""

    def __init__(self, max_missed=10, min_iou=0.2):
        self.max_missed, self.min_iou = max_missed, min_iou
        self.active, self.next_id = {}, 1

    def update(self, frame_index, plates):
        """plates: analyse() results for one frame. Returns tracks that ended."""
        unmatched = set(self.active)
        for plate in sorted(plates, key=lambda p: -p['detection_confidence']):
            best = max(unmatched, key=lambda t: _iou(self.active[t]['box'], plate['box']), default=None)
            if best is None or _iou(self.active[best]['box'], plate['box']) < self.min_iou:
                best = self.next_id
                self.next_id += 1
                self.active[best] = {'id': best, 'first': frame_index, 'readings': [], 'crops': []}
            else:
                unmatched.discard(best)
            track = self.active[best]
            track.update(box=plate['box'], last=frame_index, missed=0)
            track['readings'].append((plate['text'], plate['ocr_confidence'], plate['region']))
            if plate['text'] and (not track['crops'] or plate['ocr_confidence'] >= track['best_conf']):
                track['crops'] = [plate['crop']]
                track['best_conf'] = plate['ocr_confidence']
        ended = []
        for t in unmatched:
            self.active[t]['missed'] += 1
            if self.active[t]['missed'] > self.max_missed:
                ended.append(self.active.pop(t))
        return [summarise(t) for t in ended]

    def finish(self):
        ended = [summarise(t) for t in self.active.values()]
        self.active = {}
        return ended


def summarise(track):
    text, conf, region, agreement = vote(track['readings'])
    return {
        'track': track['id'], 'text': text, 'confidence': conf, 'region': region,
        'agreement': agreement, 'frames': len(track['readings']),
        'first_frame': track['first'], 'last_frame': track['last'],
        'uncertain': (not text or conf < pipeline.app.config['OCR_MIN_CONFIDENCE'] or agreement < 0.5),
        'crop': track['crops'][0] if track['crops'] else None,
    }


def process(source, every=1, on_plate=None, annotated=None, max_frames=None):
    """Read plates from a video source; returns one summary per tracked plate.
    on_plate(summary) is called as each plate leaves the view."""
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise OSError(f'Cannot open video source {source!r}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    tracker = PlateTracker(max_missed=max(2, int(fps / every)))
    results, index = [], 0

    def emit(items):
        for item in items:
            if item['text'] and item['frames'] >= 2:
                item['seconds'] = item['first_frame'] / fps
                results.append(item)
                if on_plate:
                    on_plate(item)

    while max_frames is None or index < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if index % every == 0:
            plates = pipeline.analyse(frame)
            emit(tracker.update(index, plates))
            if annotated:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(annotated, cv2.VideoWriter_fourcc(*'mp4v'), fps / every, (w, h))
                writer.write(pipeline.annotate_image(frame, plates))
        index += 1
    emit(tracker.finish())
    cap.release()
    if writer:
        writer.release()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='video file, webcam number, or stream URL (rtsp://...)')
    parser.add_argument('--every', type=int, default=1, help='read every Nth frame (default 1)')
    parser.add_argument('--csv', help='write one row per plate to this CSV file')
    parser.add_argument('--annotated', help='write a video with the plates outlined (.mp4)')
    parser.add_argument('--camera', default='video', help='camera or source name for the log')
    parser.add_argument('--log', action='store_true', help='save readings to the app database (see storage.py)')
    args = parser.parse_args()

    store = None
    if args.log:
        import storage
        store = storage

    def report(p):
        flag = ' (uncertain)' if p['uncertain'] else ''
        print(f"{p['seconds']:8.1f}s  {p['text']:<12} {p['region'] or '':<10} "
              f"{p['frames']:3d} frames, {p['agreement']:.0%} agree{flag}", flush=True)
        if store:
            store.log_reading(p, source=args.camera)

    start = time.time()
    plates = process(args.source, args.every, report, args.annotated)
    print(f'{len(plates)} plates in {time.time() - start:.0f} s')
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['seconds', 'text', 'region', 'confidence', 'agreement', 'frames', 'uncertain'])
            for p in plates:
                w.writerow([f"{p['seconds']:.1f}", p['text'], p['region'] or '', f"{p['confidence']:.3f}",
                            f"{p['agreement']:.2f}", p['frames'], p['uncertain']])


if __name__ == '__main__':
    main()
