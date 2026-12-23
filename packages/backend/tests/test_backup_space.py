"""Run only the pre-write space guard against disposable backup metadata."""

import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("case", "fits"),
    [
        ("local", True),
        ("offsite", True),
        ("unverified", False),
        ("wrong_checksum", False),
        ("wrong_backup", False),
        ("bad_size", False),
        ("missing", False),
        ("malformed", False),
        ("too_big", False),
        ("outgrown", False),
    ],
)
def test_backup_space_after_offsite_rotation(tmp_path, case, fits):
    previous = tmp_path / "auth-cutover-20261125T143716Z"
    previous.mkdir()
    checksum = "a" * 64
    (previous / "SHA256SUMS").write_text(checksum + "  database.dump.gpg\n")
    receipt = tmp_path / "offsite-receipts" / f"{previous.name}.json"
    receipt.parent.mkdir()
    metadata = {
        "verified": case != "unverified",
        "size": 16_400_000_000,
        "backup": "other" if case == "wrong_backup" else previous.name,
        "sha256": "b" * 64 if case == "wrong_checksum" else checksum,
    }
    if case == "local":
        (previous / "database.dump.gpg").touch()
    elif case != "missing":
        if case == "bad_size":
            metadata["size"] = -1
        if case == "too_big":
            metadata["size"] = 19_000_000_000
        receipt.write_text("{" if case == "malformed" else json.dumps(metadata))

    source = (Path(__file__).parents[3] / "scripts/auth-cutover-backup.sh").read_text()
    guard = source[
        source.index('mkdir -p "$BACKUP_ROOT"') : source.index("timestamp=$(date")
    ]
    fixture = """
set -euo pipefail
BACKUP_ROOT="$1"
DATABASE_CONTAINER=test
df() { echo 25000000000; }
stat() { echo 16400000000; }
docker() {
    if [[ "$*" == *pg_indexes_size* && "$CASE" != outgrown ]]; then
        echo 16500000000
    else
        echo 28000000000
    fi
}
"""
    result = subprocess.run(
        ["bash", "-c", 'CASE="$2"\n' + fixture + guard, "test", str(tmp_path), case],
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == fits, result.stderr
    if not fits:
        assert "Not enough disk space" in result.stderr
