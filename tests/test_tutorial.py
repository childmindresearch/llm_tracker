"""Offline tests of the main tutorial's local workflow cells."""

import ast
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
from llm_tracker.file_handlers import get_document_files, load_human_coding
from llm_tracker.outputs import RunOutput
from llm_tracker.utils import format_coding_table


def cell_source(cell_id):
    notebook = Path(__file__).parents[1] / "tutorials" / "tutorial.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return "".join(next(cell["source"] for cell in cells if cell["id"] == cell_id))


def tutorial_function(cell_id, name, namespace):
    tree = ast.parse(cell_source(cell_id))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, "<tutorial>", "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize(
    "level,metric,cutoff,summary_jaccard_threshold",
    [
        ("quotes", "jaccard", 0.45, 0.45),
        ("quotes", "jaccard", 0.6, 0.6),
        ("binary_presence", "cohens_kappa", 0.4, None),
    ],
)
def test_tutorial_flags_only_defined_scores_strictly_below_cutoff(
    level, metric, cutoff, summary_jaccard_threshold, capsys
):
    saved = {}
    settings = {}
    namespace = {
        "pd": pd,
        "comparison_level": level,
        "summary_jaccard_threshold": summary_jaccard_threshold,
        "review_scores": pd.DataFrame(
            {
                "construct": ["below", "boundary", "above", "undefined", "Overall"],
                metric: [cutoff - 0.01, cutoff, cutoff + 0.01, None, 0],
            }
        ),
        "comparison_run": SimpleNamespace(
            table=lambda name, frame: saved.update({name: frame}),
            update=lambda **kwargs: settings.update(kwargs),
        ),
        "display": lambda frame: None,
    }

    exec(cell_source("0399cbcc703a"), namespace)

    assert saved["constructs_below_agreement_review_cutoff"]["construct"].tolist() == [
        "below"
    ]
    assert saved["constructs_with_undefined_agreement"]["construct"].tolist() == [
        "undefined"
    ]
    assert settings == {"review_metric": metric, "review_cutoff": cutoff}
    assert (
        "These constructs had below moderate reliability with human codes. "
        "Consider removing or noting with an asterisk *"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    "level,metric,cutoff,extra_metrics",
    [
        ("quotes", "jaccard", 0.45, ["pr_auc"]),
        (
            "binary_presence",
            "cohens_kappa",
            0.4,
            ["pabak", "cohens_kappa", "kripp_alpha_nominal"],
        ),
    ],
)
def test_model_comparison_uses_the_same_review_rules(
    tmp_path, level, metric, cutoff, extra_metrics
):
    frame = pd.DataFrame(
        {
            "construct": ["below", "boundary", "undefined", "Overall"],
            "tp": [1, 1, 0, 2],
            "fp": [1, 1, 0, 2],
            "fn": [1, 1, 0, 2],
        }
    )
    for column in ["sensitivity", "precision", "f1", "jaccard", *extra_metrics]:
        frame[column] = 0.5
    frame[metric] = [cutoff - 0.01, cutoff, None, 0]
    source = tmp_path / "numeric_summary.csv"
    frame.to_csv(source, index=False)
    original = source.read_bytes()
    namespace = {
        "Path": Path,
        "pd": pd,
        "RunOutput": RunOutput,
        "run_model_comparison": True,
        "saved_comparison_type": level,
        "summary_csv_paths": [source],
        "model_labels": ["Test model"],
        "model_comparison_min_count": None,
        "output_root": tmp_path / "outputs",
        "display": lambda frame: None,
    }

    exec(cell_source("69d99450eb96"), namespace)

    row = namespace["model_comparison"].iloc[0]
    assert row["constructs_below_cutoff"] == "below"
    assert row["constructs_at_or_above_cutoff"] == "boundary"
    assert row["constructs_undefined"] == "undefined"
    assert row["n_constructs"] == 3
    assert source.read_bytes() == original


def study_path_resolver():
    return tutorial_function(
        "resolve-study-inputs",
        "resolve_study_path",
        {
            "Path": Path,
            "tempfile": tempfile,
            "get_document_files": get_document_files,
        },
    )


def fake_colab(monkeypatch, **members):
    module = ModuleType("google.colab")
    for name, value in members.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", module)


@pytest.mark.parametrize("source", ["path", "upload", "drive"])
def test_real_data_selection_feeds_the_same_inputs(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    namespace = {"Path": Path, "get_document_files": get_document_files}
    exec(cell_source("study-data-choice"), namespace)
    namespace["data_mode"] = {"path": "LOCAL", "upload": "UPLOAD", "drive": "DRIVE"}[
        source
    ]
    exec(cell_source("2f729c5260d0"), namespace)
    documents = tmp_path / "documents.csv"
    codebook = tmp_path / "codebook.json"
    documents.write_text("document_id,text\none,hello\n", encoding="utf-8")
    codebook.write_text('{"stress": {"definition": "Stress"}}', encoding="utf-8")

    if source == "upload":
        uploads = iter(
            [
                {"documents.csv": documents.read_bytes()},
                {"codebook.json": codebook.read_bytes()},
            ]
        )
        fake_colab(monkeypatch, files=SimpleNamespace(upload=lambda: next(uploads)))
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    elif source == "drive":
        documents = Path("/content/drive/MyDrive/study/documents.csv")
        codebook = Path("/content/drive/MyDrive/study/codebook.json")
        mounted = []
        fake_colab(monkeypatch, drive=SimpleNamespace(mount=mounted.append))
        exists, is_file = Path.exists, Path.is_file
        monkeypatch.setattr(
            Path, "exists", lambda path: path in {documents, codebook} or exists(path)
        )
        monkeypatch.setattr(
            Path, "is_file", lambda path: path in {documents, codebook} or is_file(path)
        )
        namespace.update(input_data=documents, codebook_path=codebook)
    else:
        namespace.update(input_data=documents, codebook_path=codebook)

    exec(cell_source("resolve-study-inputs"), namespace)

    assert namespace["input_data"].name == "documents.csv"
    assert namespace["codebook_path"].name == "codebook.json"
    if source == "upload":
        assert pd.read_csv(namespace["input_data"])["text"].tolist() == ["hello"]
        assert json.loads(namespace["codebook_path"].read_text()) == {
            "stress": {"definition": "Stress"}
        }
    else:
        assert namespace["input_data"] == documents
        assert namespace["codebook_path"] == codebook
    if source == "drive":
        assert mounted
        assert set(mounted) == {"/content/drive"}
    assert not (tmp_path / "tutorial_data").exists()

    exec(cell_source("84dcf3a30292"), namespace)
    assert namespace["human_source"] == "long"
    assert namespace["human_file_source"] == source


@pytest.mark.parametrize("mode", ["invalid", "REAL"])
def test_data_selection_rejects_unknown_choices(tmp_path, mode):
    namespace = {
        "Path": Path,
        "get_document_files": get_document_files,
        "data_mode": mode,
        "output_root": tmp_path,
    }
    with pytest.raises(ValueError, match="Choose data_mode"):
        exec(cell_source("resolve-study-inputs"), namespace)


def test_real_data_cannot_use_the_synthetic_reference():
    namespace = {
        "data_mode": "LOCAL",
        "human_source": "synthetic",
        "comparison_level": "quotes",
        "errors_llm": [],
        "results_llm": {"one": object()},
    }
    with pytest.raises(ValueError, match="only for DEMO mode"):
        exec(cell_source("1df4f8d74f7e"), namespace)


def test_demo_mode_loads_matching_reference_coding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {
        "Path": Path,
        "get_document_files": get_document_files,
        "load_human_coding": load_human_coding,
        "format_coding_table": format_coding_table,
        "display": lambda frame: None,
    }
    for cell_id in ["study-data-choice", "2f729c5260d0", "resolve-study-inputs"]:
        exec(cell_source(cell_id), namespace)
    document_ids = pd.read_csv(namespace["input_data"])["document_id"]
    namespace.update(results_llm=dict.fromkeys(document_ids), errors_llm=[])

    exec(cell_source("84dcf3a30292"), namespace)
    exec(cell_source("1df4f8d74f7e"), namespace)

    assert set(namespace["human_results"]) == set(document_ids)
    assert namespace["synthetic_human_path"].parent == namespace["sample_dir"]


def test_tutorial_resolves_local_paths_and_rejects_missing_inputs(tmp_path):
    resolve = study_path_resolver()
    csv_path = tmp_path / "documents.csv"
    csv_path.write_text("id,text\none,hello\n", encoding="utf-8")
    assert resolve(csv_path, "path", "documents", documents=True) == csv_path
    with pytest.raises(FileNotFoundError, match="No codebook"):
        resolve(tmp_path / "missing.json", "path", "codebook")
    with pytest.raises(ValueError, match="not a folder"):
        resolve(tmp_path, "path", "codebook")


def test_tutorial_upload_keeps_multiple_txt_documents_together(tmp_path, monkeypatch):
    fake_colab(
        monkeypatch,
        files=SimpleNamespace(
            upload=lambda: {"one.txt": b"first", "two.txt": b"second"}
        ),
    )
    folder = tmp_path / "uploads"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(folder))

    selected = study_path_resolver()("unused", "upload", "documents", documents=True)

    assert selected == folder
    assert (folder / "one.txt").read_text() == "first"
    assert (folder / "two.txt").read_text() == "second"


def test_tutorial_upload_rejects_multiple_codebooks(monkeypatch):
    fake_colab(
        monkeypatch,
        files=SimpleNamespace(upload=lambda: {"one.json": b"{}", "two.json": b"{}"}),
    )
    with pytest.raises(ValueError, match="Choose one codebook"):
        study_path_resolver()("unused", "upload", "codebook")


def test_tutorial_drive_mounts_and_limits_paths(monkeypatch):
    mounts = []
    fake_colab(monkeypatch, drive=SimpleNamespace(mount=mounts.append))
    path = Path("/content/drive/MyDrive/study/codebook.json")
    exists, is_file = Path.exists, Path.is_file
    monkeypatch.setattr(Path, "exists", lambda item: item == path or exists(item))
    monkeypatch.setattr(Path, "is_file", lambda item: item == path or is_file(item))
    resolve = study_path_resolver()

    assert resolve(path, "drive", "codebook") == path
    assert mounts == ["/content/drive"]
    with pytest.raises(ValueError, match="under /content/drive/MyDrive"):
        resolve("/tmp/outside.json", "drive", "codebook")


def test_output_tree_is_expandable_escaped_and_two_levels_deep(tmp_path):
    from html import escape

    render = tutorial_function(
        "fe338558fd77",
        "output_directory_tree",
        {"Path": Path, "escape": escape, "HTML": lambda value: value},
    )
    nested = tmp_path / "run" / "encodings"
    nested.mkdir(parents=True)
    (nested / "hidden-at-depth-three.json").write_text("{}")
    (tmp_path / "run" / "<example>.csv").touch()
    (tmp_path / "linked").symlink_to(tmp_path / "run", target_is_directory=True)

    html = render(tmp_path, max_depth=2)

    assert "<details open><summary>" in html
    assert "&lt;example&gt;.csv" in html
    assert "encodings/ (depth limit)" in html
    assert "hidden-at-depth-three.json" not in html
    assert "linked (link; not expanded)" in html
