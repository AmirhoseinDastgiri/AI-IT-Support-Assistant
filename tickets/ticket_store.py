"""Local SQLite ticket storage.

create_ticket saves a title, description, priority (P1 to P4), the creation
time and the status "open", and returns a new unique ticket ID such as
TKT-000001. get_ticket finds a ticket by its ID. Standard library only.

create_ticket can also take up to MAX_IMAGES PNG or JPEG images of at most
MAX_IMAGE_BYTES (5 MiB) each. The ticket row and its image rows are written in
one SQLite transaction: either all of them are saved or none. Images are stored
as BLOBs in ticket_images, linked to the ticket's key (the number in its ID),
and read back with get_ticket_images(ticket_id). get_ticket never returns
image data. Images are only stored: nothing sends them to a model or runs OCR.

Guide feedback: create_ticket(..., guide_feedback={...}) also stores, in the same
transaction, which approved guide was shown (guide ID, section, version, error
code) and the step the user says they tried, marked "still not fixed". It lives
in ticket_guide_feedback (one row per ticket, created on open for older
databases) and is read with get_guide_feedback(ticket_id); get_ticket, and so the
status, Priority and SLA tools, are unchanged. No chat text is stored.

Department: each ticket has a department (sales, marketing, hr or unknown) chosen
by the employee and stored in its own column; the ticket ID does not encode it.
Older databases get the column on open, with "unknown" for existing tickets; a
read-only connection to an older file reports "unknown" without changing it.

The ID is built from an AUTOINCREMENT key, so an ID is never reused, even after a
ticket row is deleted. Creation times are stored as ISO 8601 with the
Europe/Berlin offset.

Pending priority: create_ticket(..., priority=None, priority_pending=True)
saves a ticket with no priority and priority_status "pending_review" (flagged
for IT review). It gets the normal TKT ID and its creation time. The database
enforces that a ticket has either a priority (status "set") or none and the
flag. list_pending_review() returns only IDs and creation times; set_priority()
lets IT set the priority later and keeps the ID and the original creation time.
Databases created before this change are migrated in place on open.

The default database file is storage/tickets.db (not tracked by Git, never
read by the RAG ingestion); tests pass their own temporary path.
"""

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_DB = Path(__file__).resolve().parents[1] / "storage" / "tickets.db"
DB_ENV = "IT_SUPPORT_TICKET_DB"  # one setting both apps read, e.g. a synthetic demo database


def configured_db():
    """The ticket database both apps use: $IT_SUPPORT_TICKET_DB if set, else DEFAULT_DB."""
    value = os.environ.get(DB_ENV, "").strip()
    return Path(value) if value else DEFAULT_DB
BERLIN = ZoneInfo("Europe/Berlin")
PRIORITIES = ("P1", "P2", "P3", "P4")
ID_PREFIX = "TKT-"
PRIORITY_SET = "set"
PRIORITY_PENDING = "pending_review"  # no priority yet; flagged for IT review
DEPARTMENTS = ("sales", "marketing", "hr", "unknown")  # stored codes; labels are in ui_text
UNKNOWN_DEPARTMENT = "unknown"  # also every ticket saved before departments existed
MAX_IMAGES = 5
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MiB per image
MAX_STEP_CHARS = 1000  # the user's description of the guide step they tried
GUIDE_FEEDBACK_FIELDS = ("guide_id", "section_id", "version", "error_code", "attempted_step")
IMAGE_SIGNATURES = {  # checked on the bytes, not the file name
    "image/png": b"\x89PNG\r\n\x1a\n",
    "image/jpeg": b"\xff\xd8\xff",
}

TICKETS_TABLE = f"""
CREATE TABLE IF NOT EXISTS tickets (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT    NOT NULL CHECK (length(trim(title)) > 0),
    description     TEXT    NOT NULL CHECK (length(trim(description)) > 0),
    priority        TEXT    CHECK (priority IS NULL OR priority IN ({", ".join(f"'{p}'" for p in PRIORITIES)})),
    created_at      TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'open',
    priority_status TEXT    NOT NULL DEFAULT '{PRIORITY_SET}'
                    CHECK (priority_status IN ('{PRIORITY_SET}', '{PRIORITY_PENDING}')),
    {{department}},
    CHECK ((priority IS NOT NULL AND priority_status = '{PRIORITY_SET}')
        OR (priority IS NULL AND priority_status = '{PRIORITY_PENDING}'))
)"""

SCHEMA = TICKETS_TABLE + f""";
CREATE TABLE IF NOT EXISTS ticket_images (
    image_seq   INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_seq  INTEGER NOT NULL REFERENCES tickets (seq) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    filename    TEXT    NOT NULL,
    mime_type   TEXT    NOT NULL CHECK (mime_type IN ('image/png', 'image/jpeg')),
    size_bytes  INTEGER NOT NULL CHECK (size_bytes > 0 AND size_bytes <= {MAX_IMAGE_BYTES}),
    data        BLOB    NOT NULL,
    UNIQUE (ticket_seq, position)
);
CREATE TABLE IF NOT EXISTS ticket_guide_feedback (
    ticket_seq     INTEGER PRIMARY KEY REFERENCES tickets (seq) ON DELETE CASCADE,
    guide_id       TEXT    NOT NULL CHECK (length(trim(guide_id)) > 0),
    section_id     TEXT    NOT NULL CHECK (length(trim(section_id)) > 0),
    version        TEXT    NOT NULL CHECK (length(trim(version)) > 0),
    error_code     TEXT    NOT NULL CHECK (length(trim(error_code)) > 0),
    attempted_step TEXT    NOT NULL CHECK (length(trim(attempted_step)) > 0
                                           AND length(attempted_step) <= {MAX_STEP_CHARS}),
    still_not_fixed INTEGER NOT NULL CHECK (still_not_fixed = 1)
);
"""

DEPARTMENT_COLUMN = (f"department TEXT NOT NULL DEFAULT '{UNKNOWN_DEPARTMENT}' "
                     f"CHECK (department IN ({', '.join(repr(d) for d in DEPARTMENTS)}))")
TICKETS_TABLE = TICKETS_TABLE.replace("{department}", DEPARTMENT_COLUMN)
SCHEMA = SCHEMA.replace("{department}", DEPARTMENT_COLUMN)
FIELDS = ("title", "description", "priority", "priority_status", "created_at", "status", "department")
OLD_COLUMNS = "seq, title, description, priority, created_at, status"  # schema before priority_status


def image_type(data):
    """"image/png" or "image/jpeg" from the file's first bytes, else None."""
    for mime_type, signature in IMAGE_SIGNATURES.items():
        if data.startswith(signature):
            return mime_type
    return None


def check_images(images):
    """Validate (filename, bytes) pairs; return a list of problems (empty if valid)."""
    problems = []
    if len(images) > MAX_IMAGES:
        problems.append(f"at most {MAX_IMAGES} images are allowed ({len(images)} given)")
    for filename, data in images:
        if len(data) > MAX_IMAGE_BYTES:
            problems.append(f"{filename} is larger than 5 MiB")
        elif image_type(data) is None:
            problems.append(f"{filename} is not a PNG or JPEG image")
    return problems


def check_guide_feedback(feedback):
    """Validated copy of guide feedback (GUIDE_FEEDBACK_FIELDS, all non-empty text,
    the step at most MAX_STEP_CHARS) or None for none; raises ValueError otherwise."""
    if feedback is None:
        return None
    clean = {}
    for field in GUIDE_FEEDBACK_FIELDS:
        value = feedback.get(field)
        value = value.strip() if isinstance(value, str) else ""
        if not value:
            raise ValueError(f"guide feedback needs {field}")
        clean[field] = value
    if len(clean["attempted_step"]) > MAX_STEP_CHARS:
        raise ValueError(f"the tried step is longer than {MAX_STEP_CHARS} characters")
    return clean


def format_id(seq):
    return f"{ID_PREFIX}{seq:06d}"


def parse_id(ticket_id):
    """The table key for an ID such as TKT-000001 (case-insensitive), or None."""
    text = (ticket_id or "").strip().upper()
    number = text[len(ID_PREFIX):]
    if not text.startswith(ID_PREFIX) or not number.isdigit():
        return None
    return int(number)


class TicketStore:
    """One connection to a ticket database. Use as a context manager or call close()."""

    def __init__(self, path=DEFAULT_DB, read_only=False):
        """read_only=True opens an existing file with SQLite mode=ro: no migration,
        no schema creation, and any write fails. A missing file raises
        sqlite3.OperationalError instead of being created."""
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            self._conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            self._conn.row_factory = sqlite3.Row
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._migrate_priority_status()
        self._migrate_department()
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._conn:
            self._conn.executescript(SCHEMA)

    def _migrate_priority_status(self):
        """Rebuild a tickets table from before pending priorities (priority NOT
        NULL, no priority_status) in one transaction. Rows, IDs, creation times
        and the AUTOINCREMENT counter are kept; existing tickets get "set"."""
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(tickets)")]
        if not columns or "priority_status" in columns:
            return
        conn = self._conn
        conn.execute("PRAGMA foreign_keys = OFF")  # only changeable outside a transaction
        isolation, conn.isolation_level = conn.isolation_level, None
        try:
            conn.execute("BEGIN IMMEDIATE")
            counter = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'tickets'").fetchone()
            conn.execute(TICKETS_TABLE.replace("CREATE TABLE IF NOT EXISTS tickets", "CREATE TABLE tickets_new"))
            conn.execute(f"INSERT INTO tickets_new ({OLD_COLUMNS}, priority_status) "
                         f"SELECT {OLD_COLUMNS}, '{PRIORITY_SET}' FROM tickets")
            conn.execute("DROP TABLE tickets")
            conn.execute("ALTER TABLE tickets_new RENAME TO tickets")
            if counter is not None:  # never reuse an ID, even one whose row was deleted
                conn.execute("DELETE FROM sqlite_sequence WHERE name = 'tickets'")
                conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('tickets', "
                             "MAX(?, (SELECT COALESCE(MAX(seq), 0) FROM tickets)))", (counter[0],))
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise sqlite3.IntegrityError("foreign key check failed after migration")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.isolation_level = isolation

    def _migrate_department(self):
        """Add the department column to a tickets table from before departments;
        every existing ticket gets "unknown". Nothing else changes."""
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(tickets)")]
        if columns and "department" not in columns:
            with self._conn:
                self._conn.execute(f"ALTER TABLE tickets ADD COLUMN {DEPARTMENT_COLUMN}")

    def _department_sql(self):
        """The department column, or "unknown" for a database opened read-only
        before it was migrated."""
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(tickets)")]
        return "department" if "department" in columns else f"'{UNKNOWN_DEPARTMENT}' AS department"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._conn.close()

    def create_ticket(self, title, description, priority, created_at=None, images=(), priority_pending=False,
                      guide_feedback=None, department=UNKNOWN_DEPARTMENT):
        """Save a new open ticket, its images and any guide feedback, and return its ID.

        guide_feedback (optional) is the user's confirmed "I tried it; still not
        fixed" for the approved guide shown: a dict of GUIDE_FEEDBACK_FIELDS. It is
        stored in the same transaction and read back with get_guide_feedback.
        department is one of DEPARTMENTS, chosen by the employee (default
        "unknown"); it is stored in its own column, never in the ticket ID.

        created_at defaults to now in Europe/Berlin; a naive datetime is read as
        Berlin time. images is a sequence of (filename, bytes). With
        priority_pending=True, priority must be None: the ticket is saved with no
        priority and flagged for IT review. Raises ValueError for an empty title
        or description, a priority other than P1 to P4 (or any priority on a
        pending ticket), or invalid images (see check_images); nothing is saved then.
        """
        title, description = (title or "").strip(), (description or "").strip()
        priority = (priority or "").strip().upper()
        if not title:
            raise ValueError("title is required")
        if not description:
            raise ValueError("description is required")
        if priority_pending:
            if priority:
                raise ValueError("a ticket with a pending priority must not have a priority")
            priority, priority_status = None, PRIORITY_PENDING
        elif priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        else:
            priority_status = PRIORITY_SET
        created = created_at or datetime.now(BERLIN)
        created = created.replace(tzinfo=BERLIN) if created.tzinfo is None else created.astimezone(BERLIN)
        images = [(Path(filename or "image").name, bytes(data)) for filename, data in images]
        problems = check_images(images)
        if problems:
            raise ValueError("; ".join(problems))
        feedback = check_guide_feedback(guide_feedback)
        department = (department or "").strip().lower() or UNKNOWN_DEPARTMENT
        if department not in DEPARTMENTS:
            raise ValueError(f"department must be one of {', '.join(DEPARTMENTS)}")

        with self._conn:  # one transaction: the ticket and all its images, or nothing
            cursor = self._conn.execute(
                "INSERT INTO tickets (title, description, priority, priority_status, created_at, status, department) "
                "VALUES (?, ?, ?, ?, ?, 'open', ?)",
                (title, description, priority, priority_status, created.isoformat(timespec="seconds"), department),
            )
            seq = cursor.lastrowid
            self._conn.executemany(
                "INSERT INTO ticket_images (ticket_seq, position, filename, mime_type, size_bytes, data) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(seq, position, filename, image_type(data), len(data), data)
                 for position, (filename, data) in enumerate(images, start=1)],
            )
            if feedback is not None:
                self._conn.execute(
                    f"INSERT INTO ticket_guide_feedback (ticket_seq, {', '.join(GUIDE_FEEDBACK_FIELDS)}, "
                    f"still_not_fixed) VALUES (?, ?, ?, ?, ?, ?, 1)",
                    (seq, *(feedback[field] for field in GUIDE_FEEDBACK_FIELDS)),
                )
        return format_id(seq)

    def get_guide_feedback(self, ticket_id):
        """The guide feedback saved with a ticket (GUIDE_FEEDBACK_FIELDS plus
        still_not_fixed=True), or None if there is none or no such ticket."""
        seq = parse_id(ticket_id)
        if seq is None or not self._has_table("ticket_guide_feedback"):  # a read-only, older database
            return None
        row = self._conn.execute(
            f"SELECT {', '.join(GUIDE_FEEDBACK_FIELDS)}, still_not_fixed FROM ticket_guide_feedback "
            "WHERE ticket_seq = ?", (seq,)).fetchone()
        if row is None:
            return None
        return {**dict(row), "still_not_fixed": bool(row["still_not_fixed"])}

    def common_error_counts(self, now):
        """Aggregate titles/descriptions locally, without returning ticket text."""
        from tickets.common_errors import summarize

        if not self._has_table("tickets"):
            return []
        base = "SELECT t.title, t.description, t.created_at, "
        if self._has_table("ticket_guide_feedback"):
            query = (base + "f.error_code, f.guide_id, f.section_id, f.version, f.still_not_fixed "
                     "FROM tickets AS t LEFT JOIN ticket_guide_feedback AS f ON f.ticket_seq = t.seq")
        else:
            query = (base + "NULL AS error_code, NULL AS guide_id, NULL AS section_id, "
                     "NULL AS version, 0 AS still_not_fixed FROM tickets AS t")
        return summarize(self._conn.execute(query), now)

    def _has_table(self, name):
        return self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                                  (name,)).fetchone() is not None

    def ticket_exists(self, ticket_id):
        """True if a ticket has this ID (case-insensitive). Works on any schema version."""
        seq = parse_id(ticket_id)
        if seq is None or not self._has_table("tickets"):
            return False
        return self._conn.execute("SELECT 1 FROM tickets WHERE seq = ?", (seq,)).fetchone() is not None

    def get_ticket(self, ticket_id):
        """The ticket as a dict, or None if no ticket has this ID (case-insensitive)."""
        seq = parse_id(ticket_id)
        if seq is None:
            return None
        columns = ", ".join(FIELDS[:-1]) + ", " + self._department_sql()
        row = self._conn.execute(f"SELECT seq, {columns} FROM tickets WHERE seq = ?", (seq,)).fetchone()
        if row is None:
            return None
        ticket = dict(row)
        return {"ticket_id": format_id(ticket.pop("seq")), **ticket}

    def get_ticket_images(self, ticket_id):
        """The images saved with a ticket, in upload order, as dicts with
        filename, mime_type, size_bytes and data. Empty for an unknown ID."""
        seq = parse_id(ticket_id)
        if seq is None:
            return []
        rows = self._conn.execute(
            "SELECT filename, mime_type, size_bytes, data FROM ticket_images "
            "WHERE ticket_seq = ? ORDER BY position",
            (seq,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_open_tickets(self):
        """Open tickets, by ID: only ticket_id, priority, priority_status,
        created_at and department, never title, description, images or feedback. Read-only."""
        rows = self._conn.execute(
            f"SELECT seq, priority, priority_status, created_at, {self._department_sql()} "
            "FROM tickets WHERE status = 'open' ORDER BY seq"
        ).fetchall()
        return [{"ticket_id": format_id(row["seq"]), "priority": row["priority"],
                 "priority_status": row["priority_status"], "created_at": row["created_at"],
                 "department": row["department"]} for row in rows]

    def list_pending_review(self):
        """Tickets whose priority is pending IT review, oldest first: only
        ticket_id and created_at, never title, description or images."""
        rows = self._conn.execute(
            "SELECT seq, created_at FROM tickets WHERE priority_status = ? ORDER BY seq", (PRIORITY_PENDING,)
        ).fetchall()
        return [{"ticket_id": format_id(row["seq"]), "created_at": row["created_at"]} for row in rows]

    def set_priority(self, ticket_id, priority):
        """Set the priority of a ticket that is pending review. The ID and the
        original creation time stay unchanged. Returns False if no pending ticket
        has this ID; raises ValueError for a priority other than P1 to P4."""
        priority = (priority or "").strip().upper()
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        seq = parse_id(ticket_id)
        if seq is None:
            return False
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE tickets SET priority = ?, priority_status = ? WHERE seq = ? AND priority_status = ?",
                (priority, PRIORITY_SET, seq, PRIORITY_PENDING),
            )
        return cursor.rowcount == 1
