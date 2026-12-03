"""Tests for installed practice data and optional descriptives dependencies."""

import builtins
import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from llm_tracker.corpus_summary import summarize_corpus
from llm_tracker.datasets import copy_demo_data
from llm_tracker.file_handlers import get_document_files


def test_demo_data_works_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    destination = copy_demo_data("practice")

    assert destination == tmp_path / "practice"
    with (destination / "documents.csv").open() as source:
        documents = list(csv.DictReader(source))
    with (destination / "synthetic_human_coding.csv").open() as source:
        coding = list(csv.DictReader(source))
    codebook = json.loads((destination / "codebook.json").read_text())
    assert documents
    assert {row["document_id"] for row in coding} == {
        row["document_id"] for row in documents
    }
    assert {row["construct"] for row in coding} <= codebook.keys()
    for name, count in [
        ("discovery_demo.csv", 6),
        ("discovery_threshold_demo.csv", 18),
    ]:
        with (destination / name).open() as source:
            rows = list(csv.DictReader(source))
        assert len(rows) == count
        assert all(row["doc_id"] and row["text"] for row in rows)


def test_demo_data_can_be_copied_again_without_overwriting(tmp_path):
    destination = copy_demo_data(tmp_path)
    document = destination / "documents.csv"
    modified = document.stat().st_mtime_ns
    assert copy_demo_data(tmp_path) == destination
    assert document.stat().st_mtime_ns == modified

    document.write_text("My edited documents\n")
    with pytest.raises(FileExistsError, match="Choose another destination"):
        copy_demo_data(tmp_path)
    assert document.read_text() == "My edited documents\n"


@pytest.mark.parametrize(
    "notebook,cell_ids,source,path_key,count",
    [
        (
            "tutorial.ipynb",
            ["study-data-choice", "2f729c5260d0", "resolve-study-inputs"],
            "demo",
            "input_data",
            4,
        ),
        (
            "discovery_tutorial.ipynb",
            ["643091d69240", "46fea452b44e"],
            "threshold_demo",
            "input_path",
            18,
        ),
        (
            "discovery_tutorial.ipynb",
            ["643091d69240", "46fea452b44e"],
            "demo",
            "input_path",
            6,
        ),
        (
            "text_descriptives_tutorial.ipynb",
            ["input-settings", "load-documents"],
            "demo",
            "source_path",
            4,
        ),
    ],
)
def test_tutorial_demo_loading_outside_repository(
    tmp_path, monkeypatch, notebook, cell_ids, source, path_key, count
):
    tutorial = Path(__file__).parents[1] / "tutorials" / notebook
    cells = {
        cell["id"]: "".join(cell.get("source", []))
        for cell in json.loads(tutorial.read_text())["cells"]
    }
    namespace = {
        "Path": Path,
        "pd": pd,
        "get_document_files": get_document_files,
        "display": lambda frame: None,
    }
    monkeypatch.chdir(tmp_path)

    exec(cells[cell_ids[0]], namespace)
    namespace["input_source"] = source
    for cell_id in cell_ids[1:]:
        exec(cells[cell_id], namespace)

    selected = namespace[path_key]
    assert selected.is_relative_to(tmp_path / "tutorial_data")
    assert len(pd.read_csv(selected)) == count
    assert (
        namespace["output_root"].resolve() == tmp_path / namespace["output_root"].name
    )


@pytest.mark.parametrize(
    "missing", ["spacy", "textdescriptives", "unrelated_dependency"]
)
def test_descriptives_reports_missing_extra_without_masking_broken_dependencies(
    monkeypatch, missing
):
    original_import = builtins.__import__

    def import_without_dependency(name, *args, **kwargs):
        if name == "spacy" or (name == "textdescriptives" and missing == name):
            if missing == "textdescriptives" and name == "spacy":
                return object()
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_dependency)

    if missing == "unrelated_dependency":
        with pytest.raises(ModuleNotFoundError) as error:
            summarize_corpus(["Example text."])
        assert error.value.name == missing
    else:
        with pytest.raises(ImportError, match=r"llm-tracker\[descriptives\]"):
            summarize_corpus(["Example text."])
