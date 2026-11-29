"""Download (optional) and build the canonical CIC-IDS2017 parquet.

    uv run python scripts/build_cicids2017.py --download   # fetch + verify + extract + build
    uv run python scripts/build_cicids2017.py              # build from files already in raw/

Data goes to $IDS_DATA_DIR/cicids2017/ (default ./data_cache/cicids2017/, gitignored).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ids_shortcuts.data import cicids2017 as cic  # noqa: E402


def download(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "CICIDS2017_improved.zip"
    if not zpath.exists():
        typer.echo(f"downloading {cic.CORRECTED_URL} (~328 MB) ...")
        urllib.request.urlretrieve(cic.CORRECTED_URL, zpath)
    digest = cic.sha256_file(zpath)
    if digest != cic.CORRECTED_ZIP_SHA256:
        raise typer.BadParameter(
            f"sha256 mismatch for {zpath}: {digest} != {cic.CORRECTED_ZIP_SHA256}. "
            "The upstream file changed; verify it before updating the constant."
        )
    raw = cic.raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    typer.echo(f"extracted to {raw}")
    return raw


def main(download_first: bool = typer.Option(False, "--download", help="Fetch the zip first")):
    if download_first:
        download(cic.data_dir() / "downloads")
    t = time.perf_counter()
    out = cic.build_canonical()
    manifest = json.loads(out.with_name("manifest.json").read_text())
    typer.echo(f"wrote {out} ({manifest['n_rows']:,} rows) in {time.perf_counter() - t:.0f}s")
    typer.echo(json.dumps({k: manifest[k] for k in ("rows_per_day", "rows_per_label")}, indent=2))


if __name__ == "__main__":
    typer.run(main)
