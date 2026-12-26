"""Выполняем все ячейки в новом ядре и сохраняем ноутбук только после полного успеха."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run the full analysis in a fresh kernel.")
    parser.add_argument("--en", action="store_true", help="Run the English notebook")
    english = parser.parse_args().en
    notebook = ROOT / "notebooks" / ("01_sandpile_en.ipynb" if english else "01_sandpile.ipynb")
    if not any((ROOT / "data" / "raw").glob("*.csv")):
        raise SystemExit(
            "Place the 39 course CSVs in data/raw/ (see data/README.en.md). "
            "Use make check to verify saved results without the raw data."
            if english
            else "Для пересчёта поместите исходные CSV в data/raw (см. data/README.md). "
            "Проверить сохранённые результаты можно командой make check."
        )
    (ROOT / ".cache").mkdir(exist_ok=True)
    for var, directory in [
        ("MPLCONFIGDIR", "mpl"),
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_RUNTIME_DIR", "jupyter"),
    ]:
        os.environ.setdefault(var, str(ROOT / ".cache" / directory))
    os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")
    nb = nbformat.read(notebook, as_version=4)
    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        record_timing=False,
    )
    client.execute()
    nbformat.validate(nb)
    nbformat.write(nb, notebook)
    count = sum(c.cell_type == "code" for c in nb.cells)
    print(
        f"Executed {count} code cells." if english else f"Готово. Выполнено ячеек с кодом: {count}"
    )


if __name__ == "__main__":
    main()
