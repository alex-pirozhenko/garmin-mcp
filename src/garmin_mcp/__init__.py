"""
Modular MCP Server for Garmin Connect Data
"""

import base64
import json
import os
import sys
import threading
import time

import requests
from mcp.server.fastmcp import FastMCP

from garminconnect import Garmin, GarminConnectAuthenticationError, GarminConnectConnectionError, GarminConnectTooManyRequestsError

# Import all modules
from garmin_mcp import activity_management
from garmin_mcp import health_wellness
from garmin_mcp import user_profile
from garmin_mcp import devices
from garmin_mcp import gear_management
from garmin_mcp import weight_management
from garmin_mcp import challenges
from garmin_mcp import training
from garmin_mcp import workouts
from garmin_mcp import workout_templates
from garmin_mcp import data_management
from garmin_mcp import womens_health
from garmin_mcp import nutrition
from garmin_mcp import workout_builders
from garmin_mcp import courses
from garmin_mcp import activity_analysis


def is_interactive_terminal() -> bool:
    """Detect if running in interactive terminal vs MCP subprocess.

    Returns:
        bool: True if running in an interactive terminal, False otherwise
    """
    return sys.stdin.isatty() and sys.stdout.isatty()


def get_mfa() -> str:
    """Get MFA code from user input.

    Raises:
        RuntimeError: If running in non-interactive environment
    """
    if not is_interactive_terminal():
        print(
            "\nERROR: MFA code required but no interactive terminal available.\n"
            "Please run 'garmin-mcp-auth' in your terminal first.\n"
            "See: https://github.com/Taxuspt/garmin_mcp#mfa-setup\n",
            file=sys.stderr,
        )
        raise RuntimeError("MFA required but non-interactive environment")

    print(
        "\nGarmin Connect MFA required. Please check your email/phone for the code.",
        file=sys.stderr,
    )
    return input("Enter MFA code: ")


# Get credentials from environment
email = os.environ.get("GARMIN_EMAIL")
email_file = os.environ.get("GARMIN_EMAIL_FILE")
if email and email_file:
    raise ValueError(
        "Must only provide one of GARMIN_EMAIL and GARMIN_EMAIL_FILE, got both"
    )
elif email_file:
    with open(email_file, "r") as email_file:
        email = email_file.read().rstrip()

password = os.environ.get("GARMIN_PASSWORD")
password_file = os.environ.get("GARMIN_PASSWORD_FILE")
if password and password_file:
    raise ValueError(
        "Must only provide one of GARMIN_PASSWORD and GARMIN_PASSWORD_FILE, got both"
    )
elif password_file:
    with open(password_file, "r") as password_file:
        password = password_file.read().rstrip()

tokenstore = os.getenv("GARMINTOKENS") or "~/.garminconnect"
tokenstore_base64 = os.getenv("GARMINTOKENS_BASE64") or "~/.garminconnect_base64"
is_cn = os.getenv("GARMIN_IS_CN", "false").lower() in ("true", "1", "yes")

# How often the background thread touches Garmin to keep the token store alive.
# garminconnect refreshes the DI token (and rewrites the token store) whenever a
# request finds it within 15 minutes of expiry — but only when a request is
# actually made. An idle server therefore lets a ~26h access token lapse, and
# eventually the refresh token with it. One call an hour keeps the chain rolling
# no matter how long the server sits unused.
keepalive_interval = int(os.getenv("GARMIN_KEEPALIVE_SECONDS", "3600"))
# Backoff bounds for re-attempting a failed login, so a broken token store
# doesn't turn into a tight retry loop against Garmin.
retry_min_interval = int(os.getenv("GARMIN_RETRY_MIN_SECONDS", "60"))
retry_max_interval = int(os.getenv("GARMIN_RETRY_MAX_SECONDS", "1800"))


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes")


# --- Tool filtering ---------------------------------------------------------
# Optionally expose only a subset of tools, to reduce the context an LLM must
# carry. No modules are removed; tools are simply not registered when filtered.
#   GARMIN_ENABLED_TOOLS  - comma-separated allowlist; if set, ONLY these register
#   GARMIN_DISABLED_TOOLS - comma-separated denylist; ignored if an allowlist is set
# Tool names are case-insensitive. Unset = all tools register (default behaviour).
def _parse_tool_set(value):
    if not value:
        return set()
    return {name.strip().lower() for name in value.split(",") if name.strip()}


enabled_tools = _parse_tool_set(os.getenv("GARMIN_ENABLED_TOOLS"))
disabled_tools = _parse_tool_set(os.getenv("GARMIN_DISABLED_TOOLS"))


_VALID_TRANSPORTS = ("stdio", "streamable-http", "sse")


class _GarminSession:
    """Owns the Garmin client and the background thread that keeps it usable.

    The server must start and stay up even when Garmin auth is broken. Exiting
    instead is what turned a stale token into the 2026-07-30 crash loop: the
    process died, the container restarted, and every restart fired another
    email+password login at Garmin's SSO endpoint — a loop that needed a human
    with an MFA code to break.

    So a failed login leaves ``client`` as None, tools return a clear error, and
    the background thread keeps retrying on a backoff. A fresh ``garmin-mcp-auth``
    run against the same token store recovers the server with no restart at all.
    """

    def __init__(self, email, password, allow_password_login):
        self._email = email
        self._password = password
        self._allow_password_login = allow_password_login
        self._lock = threading.Lock()
        self.client = None
        self.last_error = "no login attempted yet"
        self.last_auth_ok = None

    # --- state, as reported by /healthz --------------------------------------

    def status(self) -> dict:
        with self._lock:
            client = self.client
            last_auth_ok = self.last_auth_ok
            last_error = self.last_error

        state = {
            "authenticated": client is not None,
            "token_store": os.path.expanduser(tokenstore),
        }
        if client is None:
            state["status"] = "unauthenticated"
            state["error"] = last_error
            state["remedy"] = (
                f"Run 'garmin-mcp-auth' against {os.path.expanduser(tokenstore)}; "
                "the server picks the new tokens up on its own."
            )
            return state

        state["status"] = "ok"
        expires_at = _di_token_expiry(client)
        if expires_at is not None:
            state["token_expires_at"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires_at)
            )
            state["token_expires_in_seconds"] = int(expires_at - time.time())
        if last_auth_ok is not None:
            state["seconds_since_auth_ok"] = int(time.time() - last_auth_ok)
        return state

    # --- keeping the session alive -------------------------------------------

    def login(self) -> bool:
        """Attempt a login. Returns True if the session is now usable."""
        client = init_api(
            self._email,
            self._password,
            allow_password_login=self._allow_password_login,
        )
        with self._lock:
            self.client = client
            if client is not None:
                self.last_auth_ok = time.time()
                self.last_error = ""
            else:
                self.last_error = "login failed; see the server log for the reason"
        return client is not None

    def _keepalive(self) -> None:
        """Make one authenticated call so the token store stays fresh.

        Any request through garminconnect refreshes the DI token and rewrites the
        token store when it is close to expiry, so a single cheap call is all it
        takes. Losing auth here drops the client, which flips /healthz to 503 and
        hands the retry loop back control.
        """
        with self._lock:
            client = self.client
        if client is None:
            return
        try:
            client.client.connectapi("/userprofile-service/socialProfile")
        except Exception as err:
            print(
                f"Garmin keepalive failed: {err}\n"
                "Session dropped; the server will keep retrying the token login.",
                file=sys.stderr,
            )
            with self._lock:
                self.client = None
                self.last_error = f"keepalive failed: {err}"
            return
        with self._lock:
            self.last_auth_ok = time.time()

    def _run(self) -> None:
        backoff = retry_min_interval
        while True:
            with self._lock:
                authenticated = self.client is not None
            if authenticated:
                time.sleep(keepalive_interval)
                self._keepalive()
                backoff = retry_min_interval
            else:
                time.sleep(backoff)
                if not self.login():
                    backoff = min(backoff * 2, retry_max_interval)

    def start(self) -> None:
        threading.Thread(target=self._run, name="garmin-auth", daemon=True).start()


def _di_token_expiry(garmin) -> float | None:
    """Unix expiry of the client's current DI access token, if it has one."""
    token = getattr(getattr(garmin, "client", None), "di_token", None)
    if not token:
        return None
    try:
        payload = str(token).split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return float(json.loads(base64.urlsafe_b64decode(payload))["exp"])
    except Exception:
        return None


class _GarminProxy:
    """Wraps the Garmin session to translate known runtime exceptions into clear messages.

    Without this, token expiry or rate-limiting during a tool call surfaces raw
    library tracebacks to the MCP client. The proxy intercepts each attribute
    access and, if the result is callable, wraps the call so that known Garmin
    exceptions become user-friendly strings rather than server errors.

    It resolves the client on every access rather than capturing it once, because
    the session can be unauthenticated at startup and recover later.
    """

    _MESSAGES = {
        GarminConnectAuthenticationError: (
            "Garmin authentication expired. "
            "Re-run 'garmin-mcp-auth' to refresh your tokens and restart the server."
        ),
        GarminConnectTooManyRequestsError: (
            "Garmin rate limit hit. Wait a few minutes before retrying."
        ),
        GarminConnectConnectionError: (
            "Garmin Connect is unreachable. Check your network connection or try again later."
        ),
    }

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        client = self._session.client
        if client is None:
            raise GarminConnectAuthenticationError(
                "Garmin Connect is not authenticated. Run 'garmin-mcp-auth' to "
                f"write fresh tokens to {os.path.expanduser(tokenstore)}; the "
                "server picks them up without a restart."
            )

        attr = getattr(client, name)
        if not callable(attr):
            return attr

        def _call(*args, **kwargs):
            try:
                return attr(*args, **kwargs)
            except tuple(self._MESSAGES) as exc:
                for exc_type, msg in self._MESSAGES.items():
                    if isinstance(exc, exc_type):
                        raise type(exc)(msg) from None
                raise

        return _call


def _stateless_http_enabled(transport: str) -> bool:
    """Return whether Streamable HTTP should run statelessly.

    Defaults to True for `streamable-http` so FastMCP does not hold unbounded
    in-memory StreamableHTTP sessions (the mcp SDK leaves
    `session_idle_timeout=None` by default, leaking every unclosed client
    session until OOM). Set GARMIN_MCP_STATELESS_HTTP=false to opt back into
    stateful sessions.
    """
    return _env_flag("GARMIN_MCP_STATELESS_HTTP", transport == "streamable-http")


def _parse_transport_config() -> tuple[str, str, int]:
    """Read and validate HTTP transport env vars. Raises ValueError on bad input."""
    transport = os.getenv("GARMIN_MCP_TRANSPORT", "stdio").strip().lower()
    if transport not in _VALID_TRANSPORTS:
        raise ValueError(
            f"Invalid GARMIN_MCP_TRANSPORT {transport!r}; "
            f"expected one of {', '.join(_VALID_TRANSPORTS)}"
        )
    http_host = os.getenv("GARMIN_MCP_HOST", "0.0.0.0")
    http_port = int(os.getenv("GARMIN_MCP_PORT", "8000"))
    return transport, http_host, http_port


class _ToolFilter:
    """Wraps a FastMCP app to conditionally register tools by function name.

    Modules register via ``@app.tool()``; we intercept that decorator and skip
    registration for any tool not permitted by the env-var filter. All other
    attribute access (``run``, ``resource``, ...) passes through to the app.
    """

    def __init__(self, app, enabled, disabled):
        self._app = app
        self._enabled = enabled
        self._disabled = disabled
        self._seen = set()  # tool names encountered, for typo detection

    def _allowed(self, name):
        name = name.lower()
        if self._enabled:
            return name in self._enabled
        return name not in self._disabled

    def tool(self, *args, **kwargs):
        decorator = self._app.tool(*args, **kwargs)
        # Prefer the explicit registered name if given (@app.tool(name="x")),
        # so the env-var filter matches what the user actually configures.
        explicit = kwargs.get("name") or (
            args[0] if args and isinstance(args[0], str) else None
        )

        def wrapper(fn):
            name = explicit or getattr(fn, "__name__", "")
            self._seen.add(name.lower())
            if self._allowed(name):
                return decorator(fn)
            return fn  # skip registration; tool never reaches the LLM

        return wrapper

    def unknown_filter_names(self):
        """Configured names that never matched a real tool (likely typos)."""
        configured = self._enabled or self._disabled
        return sorted(configured - self._seen)

    def __getattr__(self, item):
        return getattr(self._app, item)
# ---------------------------------------------------------------------------


def init_api(email, password, allow_password_login=True):
    """Initialize Garmin API, preferring the stored tokens.

    Args:
        email, password: credentials, used only for a password login.
        allow_password_login: when False, a failed token login returns None
            instead of falling back to email+password. Headless deployments set
            this: they cannot answer an MFA prompt, so the fallback can only
            fail, and each failed attempt is another hit on Garmin's SSO
            endpoint. ``garmin-mcp-auth`` is the one place a password is typed.
    """
    import io

    try:
        # Using Oauth1 and OAuth2 token files from directory
        print(
            f"Trying to login to Garmin Connect using token data from directory '{tokenstore}'...\n",
            file=sys.stderr,
        )

        # Using Oauth1 and Oauth2 tokens from base64 encoded string
        # print(
        #     f"Trying to login to Garmin Connect using token data from file '{tokenstore_base64}'...\n"
        # )
        # dir_path = os.path.expanduser(tokenstore_base64)
        # with open(dir_path, "r") as token_file:
        #     tokenstore = token_file.read()

        # Suppress stderr for token validation to avoid confusing library errors
        old_stderr = sys.stderr
        sys.stderr = io.StringIO()

        try:
            garmin = Garmin(is_cn=is_cn)
            garmin.login(tokenstore)
        finally:
            sys.stderr = old_stderr

    except (FileNotFoundError, GarminConnectConnectionError, GarminConnectTooManyRequestsError, GarminConnectAuthenticationError) as err:
        # Session is expired. You'll need to log in again

        if not allow_password_login:
            print(
                f"Could not log in with the tokens in '{tokenstore}': {err}\n"
                "Password login is disabled, so no credential login will be attempted.\n"
                "Run 'garmin-mcp-auth' to write fresh tokens to that path; the server\n"
                "retries on its own and needs no restart.\n",
                file=sys.stderr,
            )
            return None

        # Check if we're in a non-interactive environment without credentials
        if not is_interactive_terminal() and (not email or not password):
            print(
                "ERROR: OAuth tokens not found and no interactive terminal available.\n"
                "Please authenticate first:\n"
                "  1. Run: garmin-mcp-auth\n"
                "  2. Enter your credentials and MFA code\n"
                "  3. Restart your MCP client\n"
                f"Tokens will be saved to: {tokenstore}\n",
                file=sys.stderr,
            )
            return None

        print(
            "Login tokens not present, login with your Garmin Connect credentials to generate them.\n"
            f"They will be stored in '{tokenstore}' for future use.\n",
            file=sys.stderr,
        )
        try:
            garmin = Garmin(
                email=email, password=password, is_cn=is_cn, prompt_mfa=get_mfa, return_on_mfa=True
            )
            result1, result2 = garmin.login()
            if result1 == "needs_mfa":
                mfa_code = get_mfa()
                garmin.resume_login(result2, mfa_code)
            # Save Oauth1 and Oauth2 token files to directory for next login
            garmin.client.dump(tokenstore)
            print(
                f"Oauth tokens stored in '{tokenstore}' directory for future use. (first method)\n",
                file=sys.stderr,
            )
            # Encode Oauth1 and Oauth2 tokens to base64 string and save to file for next login (alternative way)
            expanded_tokenstore = os.path.expanduser(tokenstore)
            token_json_path = os.path.join(expanded_tokenstore, "garmin_tokens.json")
            with open(token_json_path, "r") as f:
                token_data = f.read()
            token_base64 = base64.b64encode(token_data.encode()).decode()
            dir_path = os.path.expanduser(tokenstore_base64)
            with open(dir_path, "w") as token_file:
                token_file.write(token_base64)
            print(
                f"Oauth tokens encoded as base64 string and saved to '{dir_path}' file for future use. (second method)\n",
                file=sys.stderr,
            )
        except (
            FileNotFoundError,
            GarminConnectConnectionError,
            GarminConnectTooManyRequestsError,
            GarminConnectAuthenticationError,
            requests.exceptions.HTTPError,
        ) as err:
            error_msg = str(err)

            # Provide clean, actionable error messages
            print("\nAuthentication failed.", file=sys.stderr)

            if isinstance(err, GarminConnectAuthenticationError):
                if "MFA" in error_msg or "code" in error_msg.lower():
                    print("MFA code may be incorrect or expired.", file=sys.stderr)
                else:
                    print("Invalid email or password.", file=sys.stderr)
            elif isinstance(err, GarminConnectTooManyRequestsError):
                print(
                    "Too many requests. Please wait and try again.", file=sys.stderr
                )
            elif isinstance(err, GarminConnectConnectionError):
                if "401" in error_msg or "Unauthorized" in error_msg:
                    print(
                        "Invalid credentials. Please check your email and password.",
                        file=sys.stderr,
                    )
                elif "500" in error_msg or "503" in error_msg:
                    print(
                        "Garmin Connect service issue. Please try again later.",
                        file=sys.stderr,
                    )
                else:
                    print(f"Error: {error_msg.split(':')[0]}", file=sys.stderr)
            elif isinstance(err, requests.exceptions.HTTPError):
                print("Network error. Please check your connection.", file=sys.stderr)
            else:
                print(f"Error: {error_msg.split(':')[0]}", file=sys.stderr)

            print(
                f"\nTip: Run 'garmin-mcp-auth' to authenticate interactively.",
                file=sys.stderr,
            )
            return None

    return garmin


def main():
    """Initialize the MCP server and register all tools"""

    # On Windows, stdout runs in text mode and translates \n to \r\n, which
    # breaks the MCP stdio framing that Claude Desktop and other clients expect.
    # Force binary-transparent newlines so JSON messages arrive intact.
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, newline="\n")

    # --- Transport configuration --------------------------------------------
    # By default the server speaks stdio (Claude Desktop, MCP Inspector, etc.).
    # Set GARMIN_MCP_TRANSPORT=streamable-http (or sse) to serve over HTTP.
    #   GARMIN_MCP_TRANSPORT - stdio (default) | streamable-http | sse
    #   GARMIN_MCP_HOST      - bind address for HTTP transports (default 0.0.0.0)
    #   GARMIN_MCP_PORT      - bind port for HTTP transports (default 8000)
    try:
        transport, http_host, http_port = _parse_transport_config()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    # Initialize the Garmin session. Over stdio a password login is a reasonable
    # last resort — there is a human at the terminal to answer MFA. Over HTTP
    # there is not, so the token store is the only way in unless explicitly
    # overridden with GARMIN_ALLOW_PASSWORD_LOGIN.
    allow_password_login = _env_flag(
        "GARMIN_ALLOW_PASSWORD_LOGIN", transport == "stdio"
    )
    session = _GarminSession(email, password, allow_password_login)
    if session.login():
        print("Garmin Connect client initialized successfully.", file=sys.stderr)
    else:
        # Deliberately not fatal. Exiting here restarts the container, and each
        # restart re-runs the login that just failed; serving unauthenticated
        # keeps the failure visible on /healthz without hammering Garmin.
        print(
            "Garmin Connect is not authenticated; serving anyway.\n"
            "Tools will report the auth failure and the server keeps retrying.",
            file=sys.stderr,
        )
    session.start()

    # Wrap the session so runtime auth/rate-limit errors surface as clear messages
    garmin_client = _GarminProxy(session)

    # Configure all modules with the Garmin client
    activity_management.configure(garmin_client)
    health_wellness.configure(garmin_client)
    user_profile.configure(garmin_client)
    devices.configure(garmin_client)
    gear_management.configure(garmin_client)
    weight_management.configure(garmin_client)
    challenges.configure(garmin_client)
    training.configure(garmin_client)
    workouts.configure(garmin_client)
    data_management.configure(garmin_client)
    womens_health.configure(garmin_client)
    nutrition.configure(garmin_client)
    workout_builders.configure(garmin_client)
    courses.configure(garmin_client)
    activity_analysis.configure(garmin_client)

    # Create the MCP app, wrapped so the env-var filter can drop tools.
    # host/port/stateless_http only matter for the HTTP transports; stdio ignores them.
    stateless_http = _stateless_http_enabled(transport)
    fastmcp = FastMCP(
        "Garmin Connect v1.0",
        host=http_host,
        port=http_port,
        stateless_http=stateless_http,
    )
    app = _ToolFilter(fastmcp, enabled_tools, disabled_tools)
    if enabled_tools:
        print(f"Tool filter: allowlist of {len(enabled_tools)} tool(s).", file=sys.stderr)
    elif disabled_tools:
        print(f"Tool filter: denylist of {len(disabled_tools)} tool(s).", file=sys.stderr)

    # Register tools from all modules
    app = activity_management.register_tools(app)
    app = health_wellness.register_tools(app)
    app = user_profile.register_tools(app)
    app = devices.register_tools(app)
    app = gear_management.register_tools(app)
    app = weight_management.register_tools(app)
    app = challenges.register_tools(app)
    app = training.register_tools(app)
    app = workouts.register_tools(app)
    app = data_management.register_tools(app)
    app = womens_health.register_tools(app)
    app = nutrition.register_tools(app)
    app = workout_builders.register_tools(app)
    app = courses.register_tools(app)
    app = activity_analysis.register_tools(app)

    # Register resources (workout templates)
    app = workout_templates.register_resources(app)

    # Warn about filter entries that matched no tool (most likely typos)
    unknown = app.unknown_filter_names()
    if unknown:
        print(
            f"Tool filter: warning — name(s) not found and ignored: {', '.join(unknown)}",
            file=sys.stderr,
        )

    # When serving over HTTP, expose a readiness endpoint for k8s probes. The MCP
    # endpoint itself requires a handshake and isn't probe-friendly.
    #
    # This reports *auth*, not liveness: 503 while the session is unauthenticated,
    # so k8s stops routing to a server that can't serve. Liveness belongs on the
    # shim's /health, which only asks whether the process is up — tying liveness
    # to auth is what makes a dead token restart the container forever.
    if transport != "stdio":
        from starlette.requests import Request
        from starlette.responses import JSONResponse

        @fastmcp.custom_route("/healthz", methods=["GET"])
        async def healthz(_request: "Request") -> "JSONResponse":
            state = session.status()
            return JSONResponse(
                state, status_code=200 if state["authenticated"] else 503
            )

        print(
            f"Serving MCP over {transport} on {http_host}:{http_port}",
            file=sys.stderr,
        )

    # Run the MCP server
    app.run(transport=transport)


if __name__ == "__main__":
    main()
