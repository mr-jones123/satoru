import io
import json
import sys
from pathlib import Path

import pytest

from satoru import cli as satoru


def test_mistralrs_argv_has_the_settings_that_fit_16gb_apple_silicon():
    argv = satoru.build_mistralrs_argv("/bin/mistralrs", Path("/m"), 1234)
    pairs = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert argv[:2] == ["/bin/mistralrs", "serve"]
    assert argv[argv.index("--paged-attn") + 1] == "off"
    assert argv[argv.index("--max-model-len") + 1] == str(satoru.CONTEXT)
    assert argv[argv.index("--max-num-batched-tokens") + 1] == str(satoru.PREFILL_CHUNK)
    assert argv[argv.index("-f") + 1] == satoru.MODEL_FILE
    assert argv[argv.index("-t") + 1] == "/m/tokenizer.json"
    assert argv[argv.index("-c") + 1] == "/m/chat_template.jinja"
    assert pairs["--port"] == "1234"


def test_resolve_mistralrs_prefers_the_given_path_and_fails_loud(tmp_path, monkeypatch):
    binary = tmp_path / "mistralrs"
    binary.write_text("")
    assert satoru.resolve_mistralrs(str(binary)) == str(binary)
    monkeypatch.setattr(satoru.shutil, "which", lambda _: None)
    monkeypatch.setattr(satoru, "HOME", tmp_path / "empty")
    with pytest.raises(SystemExit, match="mistral.rs not found"):
        satoru.resolve_mistralrs(None)


def test_download_model_skips_files_already_there(tmp_path, monkeypatch):
    for name in satoru.MODEL_FILES:
        (tmp_path / name).write_text("x")

    def no_network(*args, **kwargs):
        raise AssertionError("downloaded a file that was there")

    monkeypatch.setattr(satoru.urllib.request, "urlopen", no_network)
    satoru.download_model("any/repo", tmp_path)


def test_hook_spawns_a_detached_remember_on_the_transcript(tmp_path, monkeypatch):
    started = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            started.append((argv, kwargs))

    monkeypatch.setattr(satoru, "HOME", tmp_path)
    monkeypatch.setattr(satoru.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"transcript_path": "/s/x.jsonl"})))
    assert satoru.main(["remember", "--from-hook", "--root", str(tmp_path / "notes")]) == 0
    ((argv, kwargs),) = started
    assert argv[argv.index("--transcript") + 1] == "/s/x.jsonl"
    assert argv[argv.index("--root") + 1] == str(tmp_path / "notes")
    assert kwargs["start_new_session"] is True
    assert "/s/x.jsonl" in (tmp_path / "remember.log").read_text()


def test_hook_without_a_transcript_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(satoru, "HOME", tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert satoru.main(["remember", "--from-hook"]) == 1


def test_remember_needs_a_source():
    with pytest.raises(SystemExit):
        satoru.build_parser().parse_args(["remember"])
