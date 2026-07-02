#!/usr/bin/env python3
"""
Assemble the static GitHub Pages site (stlite build) into ``_site/``.

Copies the HTML entrypoint, the Python modules the browser app needs, the
bundled sample images (with a manifest) and the exported model weights, so the
result is a fully self-contained static site.

Run:

    python -m scripts.build_web [output_dir]      # default: _site
    python -m http.server -d _site 8000           # preview locally
"""
import json
import shutil
import sys
from pathlib import Path

from scripts.export_model import export_model
from src import config

ROOT = config.PROJECT_ROOT

# Python modules mounted into the stlite virtual filesystem (path is preserved).
PY_MODULES = [
    ROOT / "web" / "streamlit_app.py",   # -> streamlit_app.py (entrypoint)
    ROOT / "src" / "__init__.py",
    ROOT / "src" / "config.py",
    ROOT / "src" / "image_utils.py",
    ROOT / "src" / "webmodel.py",
]


def build(output_dir: str = "_site") -> Path:
    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    (out / "samples").mkdir(parents=True)

    # index.html
    shutil.copy2(ROOT / "web" / "index.html", out / "index.html")

    # Python modules (entrypoint at root, package modules under src/)
    for path in PY_MODULES:
        dest = out / ("streamlit_app.py" if path.name == "streamlit_app.py"
                      else f"src/{path.name}")
        shutil.copy2(path, dest)

    # Sample images + manifest
    samples = sorted(p.name for p in (ROOT / "assets" / "samples").glob("*.png"))
    for name in samples:
        shutil.copy2(ROOT / "assets" / "samples" / name, out / "samples" / name)
    (out / "samples" / "manifest.json").write_text(json.dumps(samples))

    # Exported model weights
    export_model(str(out / "model.npz"))

    # Disable Jekyll so files/underscored paths are served verbatim
    (out / ".nojekyll").touch()

    print(f"Built static site in {out}/ ({len(samples)} samples)")
    return out


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "_site")
