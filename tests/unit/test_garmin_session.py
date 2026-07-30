"""Unit tests for _GarminSession: staying up, and staying authenticated.

These cover the two halves of the 2026-07-30 crash loop: a failed login must not
be fatal, and an idle server must keep touching Garmin so its token store never
goes stale in the first place.
"""

import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from garminconnect import GarminConnectAuthenticationError

import garmin_mcp
from garmin_mcp import _GarminProxy, _GarminSession, _di_token_expiry


def _jwt(exp: float) -> str:
    """A JWT-shaped token whose payload carries only the expiry claim."""
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode()
    return f"header.{payload.rstrip('=')}.signature"


def _client(exp=None, **methods):
    client = Mock()
    client.client = Mock()
    client.client.di_token = _jwt(exp) if exp is not None else None
    for name, behaviour in methods.items():
        setattr(client.client, name, behaviour)
    return client


class TestLogin:
    def test_failed_login_leaves_session_unauthenticated(self, monkeypatch):
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: None)
        session = _GarminSession("e", "p", allow_password_login=False)

        assert session.login() is False
        assert session.client is None
        assert session.status()["status"] == "unauthenticated"

    def test_successful_login_records_the_client(self, monkeypatch):
        client = _client()
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: client)
        session = _GarminSession("e", "p", allow_password_login=False)

        assert session.login() is True
        assert session.client is client
        assert session.status()["status"] == "ok"

    def test_allow_password_login_is_passed_through(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            garmin_mcp,
            "init_api",
            lambda *a, **k: seen.update(k) or _client(),
        )
        _GarminSession("e", "p", allow_password_login=False).login()

        assert seen["allow_password_login"] is False


class TestStatus:
    def test_unauthenticated_status_names_the_remedy(self, monkeypatch):
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: None)
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()

        state = session.status()
        assert state["authenticated"] is False
        assert "garmin-mcp-auth" in state["remedy"]

    def test_authenticated_status_reports_token_expiry(self, monkeypatch):
        exp = time.time() + 3600
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: _client(exp=exp))
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()

        state = session.status()
        assert state["authenticated"] is True
        assert 3500 < state["token_expires_in_seconds"] <= 3600
        assert state["seconds_since_auth_ok"] < 5

    def test_expiry_is_omitted_when_the_token_is_unparseable(self, monkeypatch):
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: _client())
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()

        assert "token_expires_in_seconds" not in session.status()


class TestKeepalive:
    def test_keepalive_makes_an_authenticated_call(self, monkeypatch):
        connectapi = Mock(return_value={"displayName": "alice"})
        monkeypatch.setattr(
            garmin_mcp, "init_api", lambda *a, **k: _client(connectapi=connectapi)
        )
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()
        session.last_auth_ok = time.time() - 100

        session._keepalive()

        connectapi.assert_called_once_with("/userprofile-service/socialProfile")
        assert session.status()["seconds_since_auth_ok"] < 5

    def test_keepalive_failure_drops_the_session(self, monkeypatch):
        connectapi = Mock(side_effect=GarminConnectAuthenticationError("401"))
        monkeypatch.setattr(
            garmin_mcp, "init_api", lambda *a, **k: _client(connectapi=connectapi)
        )
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()

        session._keepalive()

        assert session.client is None
        assert session.status()["status"] == "unauthenticated"

    def test_keepalive_is_a_no_op_while_unauthenticated(self, monkeypatch):
        monkeypatch.setattr(garmin_mcp, "init_api", lambda *a, **k: None)
        session = _GarminSession("e", "p", allow_password_login=False)
        session.login()

        session._keepalive()  # must not raise


class TestProxyResolvesLazily:
    def test_unauthenticated_session_gives_an_actionable_error(self):
        proxy = _GarminProxy(SimpleNamespace(client=None))

        with pytest.raises(GarminConnectAuthenticationError, match="garmin-mcp-auth"):
            proxy.get_activities(0, 10)

    def test_client_appearing_later_is_picked_up_without_a_restart(self):
        session = SimpleNamespace(client=None)
        proxy = _GarminProxy(session)

        client = Mock()
        client.get_full_name.return_value = "Alice"
        session.client = client

        assert proxy.get_full_name() == "Alice"


class TestDiTokenExpiry:
    def test_reads_the_exp_claim(self):
        assert _di_token_expiry(_client(exp=1800000000.0)) == 1800000000.0

    @pytest.mark.parametrize(
        "token", [None, "", "not-a-jwt", "a.!!!not-base64!!!.c"]
    )
    def test_unusable_tokens_return_none(self, token):
        garmin = Mock()
        garmin.client = Mock()
        garmin.client.di_token = token
        assert _di_token_expiry(garmin) is None
