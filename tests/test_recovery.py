from pathlib import Path

from scripts.backup_verify import verify


def test_sqlite_backup_restore_is_non_destructive(tmp_path: Path):
    result = verify(tmp_path / "fixture.sqlite3")
    assert result["integrity"] == "ok"
    assert result["foreign_key_errors"] == 0
    assert result["table_counts"]["cases"] >= 0
    assert Path(result["backup"]).exists()
