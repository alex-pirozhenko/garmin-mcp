"""Unit tests for the shim's two health endpoints.

The split is the point: /health answers "is the process up?" and drives liveness,
/healthz answers "is Garmin auth working?" and drives readiness. Collapsing them
is what let an expired token restart the container in a loop.
"""

import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from garmin_mcp import shim


@pytest.fixture(autouse=True)
def _reset_shim_globals():
    yield
    shim.mcp_proxy_proc = None
    shim.proxy_client = None


def _response(status_code, payload):
    return httpx.Response(
        status_code,
        content=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )


class TestHealth:
    async def test_reports_ok_while_the_subprocess_runs(self):
        shim.mcp_proxy_proc = Mock(poll=Mock(return_value=None))
        assert (await shim.health())["status"] == "ok"

    async def test_reports_error_once_the_subprocess_exits(self):
        shim.mcp_proxy_proc = Mock(poll=Mock(return_value=0))
        assert (await shim.health()).status_code == 500

    async def test_does_not_consult_garmin_auth(self):
        """A pod with dead tokens is unhealthy but not stuck — liveness must not
        restart it, because the restart just re-runs the login that failed."""
        shim.mcp_proxy_proc = Mock(poll=Mock(return_value=None))
        shim.proxy_client = AsyncMock()

        assert (await shim.health())["status"] == "ok"
        shim.proxy_client.get.assert_not_called()


class TestHealthz:
    async def test_passes_the_upstream_auth_state_through(self):
        shim.proxy_client = AsyncMock()
        shim.proxy_client.get.return_value = _response(200, {"status": "ok"})

        resp = await shim.healthz()

        shim.proxy_client.get.assert_awaited_once_with("/healthz")
        assert resp.status_code == 200
        assert json.loads(resp.body)["status"] == "ok"

    async def test_passes_the_upstream_503_through(self):
        shim.proxy_client = AsyncMock()
        shim.proxy_client.get.return_value = _response(
            503, {"status": "unauthenticated"}
        )

        resp = await shim.healthz()

        assert resp.status_code == 503
        assert json.loads(resp.body)["status"] == "unauthenticated"

    async def test_unreachable_upstream_is_not_ready_rather_than_a_500(self):
        shim.proxy_client = AsyncMock()
        shim.proxy_client.get.side_effect = httpx.ConnectError("connection refused")

        resp = await shim.healthz()

        assert resp.status_code == 503
        assert json.loads(resp.body)["status"] == "starting"

    async def test_reports_not_ready_before_the_proxy_client_exists(self):
        shim.proxy_client = None

        resp = await shim.healthz()

        assert resp.status_code == 503
        assert json.loads(resp.body)["status"] == "starting"
