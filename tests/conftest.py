"""Run the notebook's real code cells once per test session, offline.

The tests execute the cells in order in one namespace, as Jupyter does. After each cell they keep
the printed text and a copy of the namespace, because the notebook reuses names such as `logreg`,
`pred` and `summary`.
"""
import contextlib
import io
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat
import pandas as pd
import pytest
import ucimlrepo

PROJECT = Path(__file__).resolve().parent.parent
NOTEBOOK = PROJECT / "heart_disease_data_exploration.ipynb"
CACHE = PROJECT / "tests" / "data" / "heart_disease.csv"


def code_cells():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    return [cell.source for cell in notebook.cells if cell.cell_type == "code"]


def cached_fetch(id):
    assert id == 45, "only the heart disease dataset is cached"
    data = pd.read_csv(CACHE)
    return SimpleNamespace(data=SimpleNamespace(features=data.drop(columns="num"), targets=data[["num"]]))


def no_network(*args, **kwargs):
    raise RuntimeError("the tests must run without network access")


class NotebookRun:
    def __init__(self, sources, namespaces, outputs):
        self.sources, self.namespaces, self.outputs = sources, namespaces, outputs

    def _find(self, marker):
        matches = [i for i, source in enumerate(self.sources) if marker in source]
        assert len(matches) == 1, f"marker {marker!r} should match one code cell, found {len(matches)}"
        return matches[0]

    def ns(self, marker):
        """Variables as they were right after the cell containing `marker`."""
        return self.namespaces[self._find(marker)]

    def out(self, marker):
        """Printed text of the cell containing `marker`, with runs of spaces collapsed."""
        text = self.outputs[self._find(marker)]
        return "\n".join(" ".join(line.split()) for line in text.splitlines())


@pytest.fixture(scope="session")
def sources():
    return code_cells()


@pytest.fixture(scope="session")
def notebook(sources, tmp_path_factory):
    namespace, namespaces, outputs = {"__name__": "__notebook__"}, [], []
    previous_folder = os.getcwd()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ucimlrepo, "fetch_ucirepo", cached_fetch)
        patch.setattr(socket.socket, "connect", no_network)
        os.chdir(tmp_path_factory.mktemp("notebook_run"))   # keeps the tracked PNG files untouched
        try:
            for number, source in enumerate(sources):
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    exec(compile(source, f"<notebook code cell {number + 1}>", "exec"), namespace)
                namespaces.append(dict(namespace))
                outputs.append(printed.getvalue())
                plt.close("all")
        finally:
            os.chdir(previous_folder)
    return NotebookRun(sources, namespaces, outputs)
