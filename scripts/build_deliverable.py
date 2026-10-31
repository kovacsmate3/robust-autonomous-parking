"""Build the submission archive ``EIENAP9-parking-deliverable.zip`` (#30).

``uv run python scripts/build_deliverable.py [--output dist/EIENAP9-parking-deliverable.zip]``

One root folder ``EIENAP9-parking/`` with the code (``src/``, ``configs/``, ``scripts/``,
``tests/``, ``pyproject.toml``, ``uv.lock``, ``.python-version``), ``report.pdf`` and
``slides.pdf`` from ``deliverables/``, the LaTeX sources and every figure they use under
``latex/``, the GIFs and key frames under ``media/`` and the archive's own ``README.md``
(``deliverables/zip-README.md``). Caches, virtual environments, ``results/`` and ``.git`` stay
out. The script refuses to write an archive over 50 MB (the course limit) and lists what it
packed. The PDFs must be built first (see ``deliverables/README.md``).
"""

import argparse
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "EIENAP9-parking"
LIMIT = 50 * 1024 * 1024
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "results"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
CODE = ["src", "configs", "scripts", "tests"]
CODE_FILES = ["pyproject.toml", "uv.lock", ".python-version"]
LATEX = {"deliverables/report/report.tex": "latex/report/report.tex"}
LATEX |= {"deliverables/slides/slides.tex": "latex/slides/slides.tex"}
PDFS = {"deliverables/report.pdf": "report.pdf", "deliverables/slides.pdf": "slides.pdf"}
INCLUDE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
FIGURE_DIRS = [ROOT / "deliverables" / "figures", ROOT / "docs" / "figures"]


def files_under(directory: Path):
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if SKIP_DIRS & set(path.relative_to(ROOT).parts) or path.suffix in SKIP_SUFFIXES:
            continue
        yield path


def figures_used(sources: list[Path]) -> dict[str, Path]:
    """Every figure the LaTeX sources include, found in the figure folders."""
    used = {}
    for source in sources:
        for name in INCLUDE.findall(source.read_text(encoding="utf-8")):
            for folder in FIGURE_DIRS:
                if (folder / name).is_file():
                    used[f"latex/figures/{name}"] = folder / name
                    break
            else:
                raise FileNotFoundError(f"{source.name} includes {name}, not in {FIGURE_DIRS}")
    return used


def plan() -> dict[str, Path]:
    """Archive path -> local file."""
    entries: dict[str, Path] = {}
    for directory in CODE:
        for path in files_under(ROOT / directory):
            entries[path.relative_to(ROOT).as_posix()] = path
    for name in CODE_FILES:
        entries[name] = ROOT / name
    for local, archived in (LATEX | PDFS).items():
        entries[archived] = ROOT / local
    entries |= figures_used([ROOT / local for local in LATEX])
    for path in files_under(ROOT / "deliverables" / "media"):
        entries["media/" + path.relative_to(ROOT / "deliverables" / "media").as_posix()] = path
    entries["README.md"] = ROOT / "deliverables" / "zip-README.md"
    return entries


def commit() -> str:
    """The packed commit, so runs made from the archive record it in ``run.yaml``."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def build(output: Path) -> None:
    entries = plan()
    missing = [str(path) for path in entries.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing: " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for archived, path in sorted(entries.items()):
            archive.write(path, f"{ARCHIVE_ROOT}/{archived}")
        archive.writestr(f"{ARCHIVE_ROOT}/COMMIT", commit() + "\n")
    size = output.stat().st_size
    print(f"{output}: {len(entries) + 1} files, {size / 1e6:.1f} MB")
    if size > LIMIT:
        output.unlink()
        raise SystemExit(f"archive over the 50 MB limit ({size} bytes); removed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist" / "EIENAP9-parking-deliverable.zip"
    )
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
