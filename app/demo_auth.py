"""Demo IT sign-in for the single local demo app (app/demo_app.py).

This is a demo gate, not real authentication: one shared IT password, no per-user
identity. It exists so the localhost demo can show the Employee / IT switch only
after IT signs in. For real use, replace it with st.login and an identity provider.

The server only ever holds a PBKDF2-SHA256 hash of the password, from the
IT_DEMO_PASSWORD_HASH environment variable. There is no default password and no
hash in the repository: without the variable, IT sign-in is off and only the
Employee view exists. Make a hash (the password is read without echo and never
printed or saved):

    venv\\Scripts\\python.exe -m app.demo_auth

The signed-in flag lives in st.session_state, which stays on the server; nothing
the browser sends (URL, query parameters, widget values) can set it. Only
sign_in() sets it, after the hash check.
"""

import base64
import getpass
import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitAPIException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tickets.ticket_store import DB_ENV, configured_db

log = logging.getLogger(__name__)

HASH_ENV = "IT_DEMO_PASSWORD_HASH"
SCHEME = "pbkdf2_sha256"
ITERATIONS = 600_000
MIN_ITERATIONS = 200_000
MIN_PASSWORD_CHARS = 12
DEMO_DB = ROOT / "storage" / "demo" / "tickets.db"  # the only database the demo app opens
SIGNED_IN_KEY = "_it_demo_signed_in"  # set only by sign_in(); not a widget key
IT_STATE_KEYS = ("ticket", "department", "rag_day")  # IT view widgets, dropped on sign-out


# --- password hash -----------------------------------------------------------------------

def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def make_hash(password: str, iterations: int = ITERATIONS, salt: bytes | None = None) -> str:
    """'pbkdf2_sha256$<iterations>$<salt>$<hash>' (base64), with a fresh random salt."""
    salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{SCHEME}${iterations}${_b64(salt)}${_b64(digest)}"


def parse_hash(stored: str) -> tuple[int, bytes, bytes]:
    """(iterations, salt, digest); ValueError if the configured value is not a usable hash."""
    parts = stored.strip().split("$")
    if len(parts) != 4 or parts[0] != SCHEME:
        raise ValueError("not a pbkdf2_sha256 hash")
    iterations = int(parts[1])
    if iterations < MIN_ITERATIONS:
        raise ValueError("too few iterations")
    salt, digest = base64.b64decode(parts[2], validate=True), base64.b64decode(parts[3], validate=True)
    if len(salt) < 16 or len(digest) != 32:
        raise ValueError("bad salt or digest length")
    return iterations, salt, digest


def verify(password: str, stored: str) -> bool:
    """True only if the password matches the hash (constant-time compare). Raises ValueError for a bad hash."""
    iterations, salt, digest = parse_hash(stored)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, digest)


def configured_hash() -> str | None:
    return os.environ.get(HASH_ENV, "").strip() or None


def sign_in_status() -> str:
    """'ready', 'off' (no hash configured) or 'broken' (the configured value is not a usable hash)."""
    stored = configured_hash()
    if stored is None:
        return "off"
    try:
        parse_hash(stored)
    except ValueError:
        return "broken"
    return "ready"


# --- demo app checks -------------------------------------------------------------------

def is_loopback(address: str | None) -> bool:
    if not address:
        return False  # Streamlit's default "" listens on every interface
    if address == "localhost":
        return True
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def startup_problem() -> str | None:
    """Why the demo app must not run, or None: it binds to localhost only and opens only the demo DB."""
    address = st.get_option("server.address")
    if not is_loopback(address):
        return (f"The demo app runs on localhost only, but the server address is {address or 'all interfaces'!r}. "
                "Start it with --server.address 127.0.0.1.")
    from tickets import ticket_tool  # where the employee view saves and looks up tickets

    demo = DEMO_DB.resolve()
    if configured_db().resolve() != demo or Path(ticket_tool.TICKET_DB).resolve() != demo:
        return f"The demo app uses only the synthetic demo database; unset {DB_ENV} or point it to {DEMO_DB}."
    return None


# --- session state ---------------------------------------------------------------------

def is_it_signed_in() -> bool:
    return st.session_state.get(SIGNED_IN_KEY) is True


def sign_in(password: str) -> str:
    """'ok', 'wrong', 'off' or 'broken'. Sets the signed-in flag only on 'ok'. Never logs the password."""
    status = sign_in_status()
    if status != "ready":
        if status == "broken":
            log.error("%s is set but is not a usable %s hash", HASH_ENV, SCHEME)
        return status
    if not verify(password, configured_hash()):
        log.warning("Demo IT sign-in: wrong password")
        return "wrong"
    st.session_state[SIGNED_IN_KEY] = True
    return "ok"


def sign_out() -> None:
    """Drop the IT flag and the IT view's state, and clear IT values from the URL.

    Unbound URL values are removed here. Values bound to IT-view widgets (bind="query-params",
    such as the ticket ID) can't be removed directly: Streamlit refuses that, which used to crash
    a sign-out from the IT view. They go with their widgets on the switch to the Employee page
    that follows every sign-out (demo_app.py), because those widgets exist only on the IT page."""
    st.session_state.pop(SIGNED_IN_KEY, None)
    for key in IT_STATE_KEYS:
        st.session_state.pop(key, None)
    for name in list(st.query_params):
        try:
            del st.query_params[name]
        except StreamlitAPIException:
            pass  # bound to an IT-view widget: dropped with the page by st.switch_page


def main() -> None:
    """Print a hash for IT_DEMO_PASSWORD_HASH. The password is read twice without echo."""
    password = getpass.getpass("Demo IT password: ")
    if len(password) < MIN_PASSWORD_CHARS:
        sys.exit(f"Use at least {MIN_PASSWORD_CHARS} characters.")
    if getpass.getpass("Repeat: ") != password:
        sys.exit("The passwords do not match.")
    print(make_hash(password))


if __name__ == "__main__":
    main()
