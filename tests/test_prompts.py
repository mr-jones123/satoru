import hashlib

from satoru.db import MemoryDB
from satoru.prompts import WRITE_SYSTEM, writer_messages

# The writer was trained on this exact prompt; a change to its text needs a new model.
WRITE_SYSTEM_SHA256 = "8ab576f928ae519792951370a3a2eff684a132fb68d966ae3b6c137eb6bf9b58"


def test_the_writer_prompt_is_the_trained_one():
    assert hashlib.sha256(WRITE_SYSTEM.encode()).hexdigest() == WRITE_SYSTEM_SHA256


def test_writer_messages_hold_header_listing_and_transcript():
    system, user = writer_messages(MemoryDB().state(), 3, "2026-03-03", "  user: hi\n")
    assert system == {"role": "system", "content": WRITE_SYSTEM}
    assert user["content"] == (
        "Session 3 (2026-03-03) has ended.\n\n## Memory now\n(empty)\n\n"
        "## Transcript\n### Session 3\nuser: hi\n\nWrite the operations."
    )
