"""docs/make_figures.py, which draws the README charts. The charts are saved into a temporary
folder here, never into docs/images/."""
import importlib.util
import os
import runpy

import cv2
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_PY = os.path.join(REPO, 'docs', 'make_figures.py')

pytest.importorskip('matplotlib')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- docs/make_figures.py ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def charts(tmp_path_factory):
    """Run make_figures.py as a program, saving into a temporary folder; returns
    {file name: (path, every text drawn on the chart)}."""
    pytest.importorskip('matplotlib')
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    out = tmp_path_factory.mktemp('charts')
    saved = {}
    real_savefig = Figure.savefig

    def savefig(fig, path, **kwargs):
        name = os.path.basename(path)
        assert os.path.dirname(path) == os.path.join(REPO, 'docs', 'images')
        texts = [t.get_text() for t in fig.findobj(Text) if t.get_text()]
        saved[name] = (str(out / name), texts, kwargs)
        real_savefig(fig, str(out / name), **kwargs)

    Figure.savefig = savefig
    try:
        runpy.run_path(FIGURES_PY, run_name='__main__')
    finally:
        Figure.savefig = real_savefig
    return saved


def test_every_chart_is_drawn_in_light_and_dark(charts):
    names = ['reading_accuracy', 'detection', 'plate_size', 'india']
    assert sorted(charts) == sorted(f'{n}_{t}.png' for n in names for t in ('light', 'dark'))
    sizes = {'reading_accuracy': (840, 1600), 'detection': (720, 1600), 'plate_size': (800, 1600), 'india': (960, 1600)}
    backgrounds = {'light': (255, 255, 255), 'dark': (0x17, 0x11, 0x0d)}   # BGR of the page colours
    for name, (path, _, kwargs) in charts.items():
        image = cv2.imread(path)
        chart, theme = name[:-4].rsplit('_', 1)
        assert image.shape[:2] == sizes[chart] and kwargs['dpi'] == 200
        assert tuple(int(v) for v in image[2, 2]) == backgrounds[theme], name
    for name in names:   # the same chart in both themes
        assert charts[f'{name}_light.png'][1] == charts[f'{name}_dark.png'][1]


def test_chart_labels_match_the_readme(charts):
    readme = open(os.path.join(REPO, 'README.md'), encoding='utf-8').read()

    def labels(name):
        return charts[f'{name}_light.png'][1]

    # the headline row of the README: reading 96% (was 26%), Indian plates 87% (was 28%), detection 0.98 / 0.99
    assert '| **96%** (was 26%) | **87%** (was 28%) | **0.98 / 0.99** (was 0.77 / 0.84) |' in readme
    assert {'26%', '96%', 'Reading the plate text'} <= set(labels('reading_accuracy'))
    assert {'28%', '87%', 'Indian and blurry plates'} <= set(labels('india'))
    assert {'0.77', '0.98', '0.84', '0.99', 'Finding the plate'} <= set(labels('detection'))
    assert '| As photographed | 28% (77/271) | 49% (132/271) | **87%** (235/271) |' in readme
    assert '49%' in labels('india')


def test_figure_helpers_draw_what_they_are_given(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    figures = load(FIGURES_PY, 'make_figures')
    monkeypatch.setattr(figures, 'OUT', str(tmp_path))
    t = figures.THEMES['dark']
    fig, ax = figures.plt.subplots(figsize=(4, 2))
    figures.style(ax, t, 50)
    figures.grouped(ax, t, [('a', [10, 20]), ('b', [30, 40])], [('x', 'before'), ('y', 'now')], '{:.1f}')
    assert ax.get_xlim() == (0, 50)
    assert [p.get_width() for p in ax.patches] == [10, 20, 30, 40]
    assert [tx.get_text() for tx in ax.texts] == ['10.0', '20.0', '30.0', '40.0']
    assert [tl.get_text() for tl in ax.get_yticklabels()] == ['a', 'b']
    figures.save(fig, 'test', 'dark')
    assert os.listdir(tmp_path) == ['test_dark.png']
