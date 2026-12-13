"""Keep the local pairing secret outside the checkout."""
import os
from pathlib import Path
import secrets
import tempfile


def pairing_key(directory=None):
    directory = Path(directory or Path.home() / "Library/Application Support/RunScope")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / "pairing.key"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as tmp:
            tmp.write(secrets.token_urlsafe(24))
        try:
            os.link(tmp.name, target)
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp.name)
    value = target.read_text().strip()
    if len(value) != 32:
        raise RuntimeError("RunScope 연결 코드 파일을 확인하세요.")
    return value
