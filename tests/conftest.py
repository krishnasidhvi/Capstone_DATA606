import pytest

import app as app_module


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Every test gets its own empty database, no CSRF tokens and no rate limit
    (tests that check those switch them back on)."""
    monkeypatch.setenv('DATABASE_PATH', str(tmp_path / 'plates.db'))
    app_module.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False, RATE_LIMIT_PER_MINUTE=0)
    app_module._recent.clear()
    yield
