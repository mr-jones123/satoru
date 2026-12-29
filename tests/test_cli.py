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
    monkeypatch.setenv("SATORU_HOME", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="mistral.rs not found"):
        satoru.resolve_mistralrs(None)


def test_download_model_skips_files_already_there(tmp_path, monkeypatch):
    for name in satoru.MODEL_FILES:
        (tmp_path / name).write_text("x")

    def no_network(*args, **kwargs):
        raise AssertionError("downloaded a file that was there")

    monkeypatch.setattr(satoru.urllib.request, "urlopen", no_network)
    satoru.download_model("any/repo", tmp_path)


def test_download_model_names_the_missing_file(tmp_path, monkeypatch):
    (tmp_path / "tokenizer.json").write_text("x")
    asked = []

    def fake_urlopen(request, timeout):
        asked.append(request.full_url)
        if request.full_url.endswith("chat_template.jinja"):
            return io.BytesIO(b"template")
        raise satoru.urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(satoru.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit, match=f"any/repo has no file {satoru.MODEL_FILE}"):
        satoru.download_model("any/repo", tmp_path)
    assert [u.rsplit("/", 1)[1] for u in asked] == ["chat_template.jinja", satoru.MODEL_FILE]
    assert (tmp_path / "chat_template.jinja").read_text() == "template"
    assert not list(tmp_path.glob("*.part"))


def test_hook_spawns_a_detached_remember_on_the_transcript(tmp_path, monkeypatch):
    started = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            started.append((argv, kwargs))

    monkeypatch.setenv("SATORU_HOME", str(tmp_path))
    monkeypatch.setattr(satoru.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"transcript_path": "/s/x.jsonl"})))
    assert satoru.main(["remember", "--from-hook", "--url", "http://127.0.0.1:9"]) == 0
    ((argv, kwargs),) = started
    assert argv[argv.index("--transcript") + 1] == "/s/x.jsonl"
    assert argv[argv.index("--url") + 1] == "http://127.0.0.1:9"
    assert kwargs["start_new_session"] is True
    assert "/s/x.jsonl" in (tmp_path / "remember.log").read_text()


def test_hook_without_a_transcript_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("SATORU_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert satoru.main(["remember", "--from-hook"]) == 1


def test_remember_needs_a_source():
    with pytest.raises(SystemExit):
        satoru.build_parser().parse_args(["remember"])


def test_ensure_server_running_spawns_once_and_waits(tmp_path, monkeypatch):
    started = []
    checks = iter([False, False, True])

    class FakeProc:
        def poll(self):
            return None

    def fake_popen(argv, **kwargs):
        started.append((argv, kwargs))
        return FakeProc()

    monkeypatch.setenv("SATORU_HOME", str(tmp_path))
    monkeypatch.setattr(satoru, "server_healthy", lambda url, timeout=1.5: next(checks, True))
    monkeypatch.setattr(satoru.subprocess, "Popen", fake_popen)

    assert satoru.ensure_server_running("http://127.0.0.1:7299", timeout=5) is True
    assert len(started) == 1
    argv, kwargs = started[0]
    assert argv[-3:] == ["start", "--port", "7299"]
    assert kwargs["start_new_session"] is True
    assert "auto-starting satoru on port 7299" in (tmp_path / "server.log").read_text()
