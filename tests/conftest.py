import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_storage_db(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_DB_PATH", str(tmp_path / "test_ai_service.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
