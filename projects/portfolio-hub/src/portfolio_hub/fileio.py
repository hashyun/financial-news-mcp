"""파일 쓰기: 있는 파일은 --force 없이는 덮어쓰지 않고, 덮어쓸 때는 백업을 남긴다."""
from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path


class OverwriteRefused(FileExistsError):
    """이미 있는 파일을 force 없이 쓰려고 했을 때."""


def safe_write(path: str | Path, text: str, *, force: bool = False, now: datetime | None = None) -> Path | None:
    """text 를 path 에 쓴다. 백업을 만들었으면 그 경로를, 아니면 None 을 돌려준다.

    백업 이름은 <이름>.bak.<YYYYmmdd-HHMMSS> 이고 원본과 같은 폴더에 둔다.
    """
    target = Path(path)
    backup: Path | None = None
    if target.exists():
        if not force:
            raise OverwriteRefused(f"이미 있는 파일이다: {target} (덮어쓰려면 --force, 이전 파일은 백업된다)")
        stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
        backup = target.with_name(f"{target.name}.bak.{stamp}")
        n = 1
        while backup.exists():
            backup = target.with_name(f"{target.name}.bak.{stamp}-{n}")
            n += 1
        shutil.copy2(target, backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)   # 보유 내역이 들어 있으므로 본인만 읽게 한다 (Windows 에서는 효과가 없다)
    except OSError:
        pass
    tmp.replace(target)
    return backup
