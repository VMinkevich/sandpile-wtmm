"""Выполняем все ячейки в новом ядре и сохраняем ноутбук только после полного успеха."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_sandpile.ipynb"


def main():
    if not any((ROOT / "data" / "raw").glob("*.csv")):
        raise SystemExit(
            "Для пересчёта поместите исходные CSV в data/raw (см. data/README.md). "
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
    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        record_timing=False,
    )
    client.execute()
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK)
    print(f"Готово. Выполнено ячеек с кодом: {sum(c.cell_type == 'code' for c in nb.cells)}")


if __name__ == "__main__":
    main()
