import pytest

from satoru.gate import find_secret, gate_ops
from satoru.ops import EntityOp, EventOp, SetOp

SECRETS = [
    "sk-proj-abcdEFGH1234ijklMNOP5678",
    "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6",
    "github_pat_11ABCDEFG0123456789_abcdefghij",
    "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz",
    "xoxb-1234567890-abcdefghij",
    "AKIAIOSFODNN7EXAMPLE",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "-----BEGIN RSA PRIVATE KEY-----",
    "password = hunter2hunter2",
    "the api key is Zq8vLm2Rk",
    "postgres://app:s3cretpass@db:5432/app",
    "Xk9mQ2vB7nR4tY6wP1zL8cJ3hF5dG0sA",
]
ORDINARY = [
    "9090",
    "/srv/billing/config.yaml",
    "~/.config/satoru/settings.toml",
    "postgres://db.internal:5432/app",
    "Dana Okafor",
    "a3f9c2e1b7d04568a3f9c2e1b7d04568a3f9c2e1",
    "token bucket rate limiting",
    "use the password manager for credentials",
    "registry.example.com/team/billing-api:1.4.2",
]


@pytest.mark.parametrize("value", SECRETS)
def test_each_credential_kind_is_found(value):
    assert find_secret(f"value: {value}") is not None


@pytest.mark.parametrize("value", ORDINARY)
def test_ordinary_values_pass(value):
    assert find_secret(value) is None


def test_gate_drops_ops_holding_a_secret_in_any_field():
    ops = (
        EntityOp("billing", "billing", "service", ("hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz",)),
        SetOp("billing", "deploy token", "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6", "user"),
        SetOp("api", "port", "9090", "user"),
        EventOp("pasted AKIAIOSFODNN7EXAMPLE into chat", "event", None),
    )
    kept, dropped = gate_ops(ops)
    assert kept == (ops[2],)
    assert dropped == 3
