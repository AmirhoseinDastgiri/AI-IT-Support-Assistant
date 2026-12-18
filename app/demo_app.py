"""One local demo app for both views: Employee (app/employee_app.py) and IT
(app/it_demo_app.py), reused as they are.

- Localhost only and synthetic data only: the app refuses to run unless the server
  listens on a loopback address and the ticket database is storage/demo/tickets.db
  (demo_auth.startup_problem). app/.streamlit/config.toml binds 127.0.0.1.
- Every visitor starts in the Employee view. The sidebar has a demo IT sign-in that
  checks the password against the configured PBKDF2 hash on the server
  (demo_auth.py, IT_DEMO_PASSWORD_HASH; there is no default password).
- The IT page is registered with st.navigation only after IT signs in, so a direct
  URL such as /it falls back to the Employee view and the IT page never runs. The
  IT page also checks the sign-in itself before it reads anything.
- After sign-in, an Employee / IT switch appears. Sign out returns to Employee,
  hides the switch and clears the IT view's state and URL values.

    $env:IT_DEMO_PASSWORD_HASH = "<output of: venv\\Scripts\\python.exe -m app.demo_auth>"
    venv\\Scripts\\streamlit.exe run app\\demo_app.py --server.port 8603 --server.address 127.0.0.1
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root, so the packages import when Streamlit runs this file
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import demo_auth, ui_text
from tickets.ticket_store import DB_ENV

os.environ.setdefault(DB_ENV, str(demo_auth.DEMO_DB))  # before any page imports the ticket modules

IT_URL_PATH = "it"


def t(key: str) -> str:
    return ui_text.t(key, st.session_state.get("lang") or ui_text.DEFAULT_LANGUAGE)


def sign_in_form() -> None:
    status = demo_auth.sign_in_status()
    with st.expander(t("it_sign_in"), icon=":material/lock:"):
        if status != "ready":
            st.caption(t("sign_in_off" if status == "off" else "sign_in_broken"))
            return
        with st.form("it_sign_in_form", clear_on_submit=True, border=False):
            password = st.text_input(t("it_password"), type="password", key="it_password",
                                     autocomplete="current-password")
            submitted = st.form_submit_button(t("sign_in"), icon=":material/login:")
        if submitted:
            result = demo_auth.sign_in(password)
            if result == "ok":
                st.rerun()  # the switch appears; the view stays Employee
            st.error(t("wrong_password") if result == "wrong" else t("sign_in_broken"), icon=":material/error:")


def view_switch(current: str, pages: dict) -> None:
    st.caption(t("signed_in_it"))
    # The key follows the current view, so the control always shows where you are, also after a page change.
    choice = st.segmented_control(t("view"), list(pages), format_func=lambda view: t(f"view_{view}"),
                                  default=current, required=True, key=f"view_switch_{current}")
    if choice and choice != current:
        st.switch_page(pages[choice])
    if st.button(t("sign_out"), key="it_sign_out", icon=":material/logout:"):
        demo_auth.sign_out()
        st.switch_page(pages["employee"])  # still registered in this run; the next run has no IT page


st.set_page_config(page_title="IT support demo", page_icon=":material/support_agent:", layout="wide")

problem = demo_auth.startup_problem()
if problem:
    st.error(problem, icon=":material/block:")
    st.stop()

pages = {"employee": st.Page("employee_app.py", title=t("view_employee"), icon=":material/chat:", default=True)}
if demo_auth.is_it_signed_in():  # server-side flag, set only after the hash check
    pages["it"] = st.Page("it_demo_app.py", title=t("view_it"), icon=":material/support_agent:",
                          url_path=IT_URL_PATH)
page = st.navigation(list(pages.values()), position="hidden")

with st.sidebar:
    if "it" in pages:
        view_switch("it" if page.url_path == IT_URL_PATH else "employee", pages)
    else:
        sign_in_form()

page.run()
