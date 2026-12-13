import pytest

from satoru.ops import EntityOp, EventOp, NoneOp, OpError, SetOp, format_ops, parse_ops


def test_parses_every_kind_and_round_trips():
    text = "\n".join(
        [
            '{"op": "entity", "id": "sierra-pve", "name": "sierra-pve", "type": "host", "aliases": ["sierra hypervisor"]}',
            '{"op": "set", "entity": "sierra-pve", "attribute": "host RAM reservation", "value": "412GiB", "source": "user"}',
            '{"op": "retract", "entity": "sierra-pve", "attribute": "old port"}',
            '{"op": "event", "text": "debugging the VPN", "kind": "state"}',
            '{"op": "link", "src": "cedar-vesper", "relation": "runs on", "dst": "sierra-pve"}',
            '{"op": "merge", "from": "scratch-nas-2", "into": "scratch-nas"}',
            '{"op": "expire", "event": "e1"}',
            '{"op": "none"}',
        ]
    )
    ops = parse_ops(text)
    assert [type(op).__name__ for op in ops] == [
        "EntityOp",
        "SetOp",
        "RetractOp",
        "EventOp",
        "LinkOp",
        "MergeOp",
        "ExpireOp",
        "NoneOp",
    ]
    assert ops[0] == EntityOp("sierra-pve", "sierra-pve", "host", ("sierra hypervisor",))
    assert ops[3] == EventOp("debugging the VPN", "state", None)
    assert parse_ops(format_ops(ops)) == ops


def test_accepts_one_code_fence():
    assert parse_ops('```json\n{"op": "none"}\n```') == (NoneOp(),)


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        '{"op": "delete", "path": "x"}',
        '{"op": "set", "entity": "a", "attribute": "b", "value": "c"}',
        '{"op": "set", "entity": "a", "attribute": "b", "value": "c", "source": "user", "extra": 1}',
        '{"op": "set", "entity": "a", "attribute": "b", "value": "c", "source": "web"}',
        '{"op": "set", "entity": "a", "attribute": "", "value": "c", "source": "user"}',
        '{"op": "set", "entity": "a", "attribute": "b", "value": 5, "source": "user"}',
        '{"op": "entity", "id": "Sierra PVE", "name": "x", "type": "host", "aliases": []}',
        '{"op": "entity", "id": "x", "name": "x", "type": "planet", "aliases": []}',
        '{"op": "entity", "id": "x", "name": "x", "type": "host", "aliases": "y"}',
    ],
)
def test_any_bad_line_fails_the_whole_answer(line):
    good = '{"op": "set", "entity": "a", "attribute": "b", "value": "c", "source": "user"}'
    with pytest.raises(OpError, match="line 2"):
        parse_ops(good + "\n" + line)


def test_an_empty_answer_fails():
    with pytest.raises(OpError):
        parse_ops("   ")


def test_set_op_fields():
    assert parse_ops('{"op": "set", "entity": "a", "attribute": "b", "value": "c", "source": "tool"}') == (
        SetOp("a", "b", "c", "tool"),
    )
