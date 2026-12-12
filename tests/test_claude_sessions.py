import json

from satoru.claude_sessions import TOOL_RESULT_CHARS, keep_recent, render_session


def _write(path, events):
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


def _user(content, **extra):
    return {"type": "user", "message": {"role": "user", "content": content}, **extra}


def _assistant(*blocks):
    return {"type": "assistant", "message": {"role": "assistant", "content": list(blocks)}}


def test_render_session_keeps_speech_and_tool_results_in_order(tmp_path):
    session = _write(
        tmp_path / "s.jsonl",
        [
            {"type": "summary", "summary": "ignored"},
            _user("Move the API to port 8443."),
            _assistant(
                {"type": "thinking", "thinking": "private"},
                {"type": "text", "text": "Checking the config."},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "cat api.toml"}},
            ),
            _user([{"type": "tool_result", "tool_use_id": "t1", "content": "port = 8080\nhost = api"}]),
            _assistant({"type": "text", "text": "Changed it to 8443."}),
        ],
    )
    assert render_session(session, budget_chars=10_000).splitlines() == [
        "user: Move the API to port 8443.",
        "assistant: Checking the config.",
        "tool: port = 8080",
        "tool: host = api",
        "assistant: Changed it to 8443.",
    ]


def test_render_session_drops_side_chains_summaries_reminders_and_interrupts(tmp_path):
    session = _write(
        tmp_path / "s.jsonl",
        [
            _user("from a subagent", isSidechain=True),
            _user("earlier work, summarized", isCompactSummary=True),
            _user("Keep <system-reminder>do this</system-reminder> the cache on."),
            _user([{"type": "text", "text": "[Request interrupted by user]"}]),
            _user([{"type": "image", "source": {"data": "xx"}}]),
            "not json",
        ],
    )
    assert render_session(session, budget_chars=10_000) == "user: Keep the cache on."


def test_tool_results_are_cut_and_list_contents_joined(tmp_path):
    long = "x" * (TOOL_RESULT_CHARS + 500)
    session = _write(
        tmp_path / "s.jsonl",
        [_user([{"type": "tool_result", "content": [{"type": "text", "text": long}, {"type": "image"}]}])],
    )
    assert render_session(session, budget_chars=10_000) == "tool: " + "x" * TOOL_RESULT_CHARS


def test_keep_recent_keeps_the_newest_lines_that_fit():
    assert keep_recent(["user: one", "user: two", "user: three"], budget_chars=22) == "user: two\nuser: three"
    assert keep_recent(["user: abcdefgh"], budget_chars=4) == "efgh"
    assert keep_recent([], budget_chars=10) == ""
