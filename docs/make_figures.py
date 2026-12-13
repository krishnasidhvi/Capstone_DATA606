"""Draw the README charts into docs/images/ (light and dark versions).

    pip install matplotlib
    python docs/make_figures.py

The numbers are the outputs of evaluate.py and of the experiments described
in the README; update them here after re-measuring.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images')
THEMES = {
    'light': dict(surface='#ffffff', text='#191919', muted='#666666', grid='#e6e6e6',
                  before='#b9b9b9', now='#257de0', second='#f47230'),
    'dark': dict(surface='#0d1117', text='#efefef', muted='#9c9c9c', grid='#30363d',
                 before='#6b6b6b', now='#338ced', second='#e76624'),
}


def style(ax, t, xmax=100):
    ax.set_facecolor(t['surface'])
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(t['grid'])
    ax.tick_params(colors=t['muted'], length=0, labelsize=10)
    ax.set_xlim(0, xmax)
    ax.xaxis.grid(True, color=t['grid'], linewidth=1)
    ax.set_axisbelow(True)


def grouped(ax, t, rows, series, fmt='{:.0f}%'):
    """rows: [(label, [value per series])]; series: [(name, colour key)]."""
    h = 0.34
    for i, (label, values) in enumerate(rows):
        for j, value in enumerate(values):
            y = -i + (0.5 - j) * (h + 0.04)
            ax.barh(y, value, height=h, color=t[series[j][1]])
            ax.text(value + 0.012 * ax.get_xlim()[1], y, fmt.format(value), va='center', ha='left', color=t['text'], fontsize=10)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([r[0] for r in rows], color=t['text'], fontsize=10.5)
    ax.set_ylim(-len(rows) + 0.45, 0.55)


def legend(fig, t, series, y=0.9):
    handles = [plt.Rectangle((0, 0), 1, 1, color=t[c]) for _, c in series]
    fig.legend(handles, [n for n, _ in series], loc='upper left', bbox_to_anchor=(0.012, y), ncol=len(series),
               frameon=False, labelcolor=t['text'], fontsize=10, handlelength=1, handleheight=1)


def title(fig, t, text, sub):
    fig.text(0.02, 0.965, text, color=t['text'], fontsize=14, fontweight='bold', va='top')
    fig.text(0.02, 0.965 - 0.27 / fig.get_figheight(), sub, color=t['muted'], fontsize=10, va='top')


def save(fig, name, theme):
    fig.savefig(os.path.join(OUT, f'{name}_{theme}.png'), dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def reading(theme, t):
    series = [('EasyOCR (before)', 'before'), ('Plate reader (now)', 'now')]
    rows = [
        ('Whole plate exactly right\n74 benchmark plates', [100 * 19 / 74, 100 * 71 / 74]),
        ('Detected and read right\nsame 74 plates', [100 * 15 / 74, 100 * 69 / 74]),
        ('Whole plate exactly right\n50 plates, second dataset', [100 * 8 / 50, 100 * 49 / 50]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=t['surface'])
    fig.subplots_adjust(left=0.3, right=0.95, top=0.74, bottom=0.1)
    style(ax, t, 108)
    grouped(ax, t, rows, series)
    ax.set_xticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
    title(fig, t, 'Reading the plate text', 'Share of plates read correctly')
    legend(fig, t, series, 0.85)
    save(fig, 'reading_accuracy', theme)


def detection(theme, t):
    series = [('YOLOv8n, 245 photos (before)', 'before'), ('YOLO26s, 3,369 photos (now)', 'now')]
    panels = [
        ('882 unseen photos, second dataset', [('Precision', [0.773, 0.986]), ('Recall', [0.843, 0.983])]),
        ('Roboflow test split, 45 plates', [('Precision', [39 / 42, 39 / 40 + 1e-9]), ('Recall', [0.867, 0.867])]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), facecolor=t['surface'])
    fig.subplots_adjust(left=0.11, right=0.96, top=0.64, bottom=0.12, wspace=0.42)
    for ax, (name, rows) in zip(axes, panels):
        style(ax, t, 1.14)
        grouped(ax, t, rows, series, '{:.2f}')
        ax.set_xticks([0, 0.5, 1.0], ['0', '0.5', '1.0'])
        ax.set_title(name, color=t['text'], fontsize=10.5, loc='left', pad=8)
    title(fig, t, 'Finding the plate', 'Precision and recall at the app settings (IoU ≥ 0.5)')
    legend(fig, t, series, 0.84)
    save(fig, 'detection', theme)


def plate_size(theme, t):
    series = [('Plate reader alone', 'now'), ('With super-resolution first', 'second')]
    rows = [
        ('Full size', [100 * 119 / 124, 100 * 119 / 124]),
        ('Shrunk to half size', [100 * 73 / 124, 100 * 75 / 124]),
        ('Shrunk to one third', [100 * 33 / 124, 100 * 34 / 124]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.0), facecolor=t['surface'])
    fig.subplots_adjust(left=0.24, right=0.95, top=0.72, bottom=0.1)
    style(ax, t, 108)
    grouped(ax, t, rows, series)
    ax.set_xticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
    title(fig, t, 'Small plates are the weak spot',
          'Share of 124 labelled plates read exactly right; super-resolution does not recover them')
    legend(fig, t, series, 0.84)
    save(fig, 'plate_size', theme)


def india(theme, t):
    series = [('Original reader', 'before'), ('+ Indian format rule', 'second'), ('+ fine-tuned Indian reader (now)', 'now')]
    n = 271
    rows = [
        ('As photographed', [100 * 77 / n, 100 * 132 / n, 100 * 235 / n]),
        ('Shrunk to 20 px tall\nand blurred', [100 * 5 / n, 100 * 11 / n, 100 * 135 / n]),
        ('Shrunk to 14 px tall\nand blurred', [0, 0, 100 * 26 / n]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=t['surface'])
    fig.subplots_adjust(left=0.24, right=0.95, top=0.74, bottom=0.09)
    style(ax, t, 108)
    h = 0.26
    for i, (label, values) in enumerate(rows):
        for j, value in enumerate(values):
            y = -i + (1 - j) * (h + 0.03)
            ax.barh(y, value, height=h, color=t[series[j][1]])
            ax.text(value + 1.2, y, f'{value:.0f}%', va='center', ha='left', color=t['text'], fontsize=9.5)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([r[0] for r in rows], color=t['text'], fontsize=10.5)
    ax.set_ylim(-len(rows) + 0.5, 0.55)
    ax.set_xticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
    title(fig, t, 'Indian and blurry plates',
          'Share of 132 held-out Indian plates (271 photos) read exactly right')
    legend(fig, t, series, 0.86)
    save(fig, 'india', theme)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for theme, t in THEMES.items():
        reading(theme, t)
        detection(theme, t)
        plate_size(theme, t)
        india(theme, t)
    print('Wrote charts to', OUT)
