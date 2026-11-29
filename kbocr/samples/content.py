"""Fictional service-manual text used by the sample pages.

All names, places and codes are invented for testing.  No real company,
person or address is referenced anywhere in this file.

Each page is a list of ``(text, ruled)`` rows.  ``ruled=True`` marks rows that
belong to a table: the renderer draws the box around them, which is what the
table-line filter in the ingestion path has to cope with.
"""

from __future__ import annotations

Row = tuple[str, bool]


def _rows(*pairs: tuple[str, bool] | str) -> list[Row]:
    """Normalise ``str`` and ``(text, ruled)`` entries into one row list."""

    out: list[Row] = []
    for item in pairs:
        if isinstance(item, str):
            out.append((item, False))
        else:
            out.append(item)
    return out


PAGE_1_TITLE = "MEMBER SPACE SERVICE MANUAL"

PAGE_1_ROWS: list[Row] = _rows(
    "SECTION 1 GENERAL",
    "This manual describes the standard service flow of a member",
    "space. It is an invented document used only for OCR testing.",
    "",
    "1.1 Scope",
    "The desk team receives a request, logs it in the work queue and",
    "assigns an owner within one working day. Every request keeps its",
    "own record until the visitor confirms the result.",
    "",
    "1.2 Opening hours",
    "The service desk opens at 09:00 and closes at 18:00",
    "from Monday to Friday. A duty phone stays available during",
    "public holidays. Requests filed after closing time are queued",
    "for the next working day.",
    "",
    "1.3 Equipment check",
    "Before each shift the duty officer checks the printer, the",
    "badge reader and the meeting room screens, then signs the",
    "check sheet.",
    "",
    "TABLE 1 DUTY ROSTER",
    ("SHIFT START END OWNER", True),
    ("MORNING 09:00 13:00 DESK A", True),
    ("AFTERNOON 13:00 18:00 DESK B", True),
    ("NIGHT 18:00 21:00 DUTY PHONE", True),
    "",
    "1.4 Records",
    "Signed check sheets are kept for two years. The archive",
    "index lists the sheet number, the shift and the officer",
    "on duty.",
)

PAGE_2_TITLE = "MEMBER SPACE SERVICE MANUAL"

PAGE_2_ROWS: list[Row] = _rows(
    "SECTION 2 REQUEST HANDLING",
    "This page lists the steps a desk officer follows after a",
    "request is accepted. All examples use invented room and",
    "ticket numbers.",
    "",
    "2.1 Accept the request",
    "Read the request, confirm the visitor name and record the",
    "room code. If the request needs a specialist, note the skill",
    "label and forward it to the pool before the end of the shift.",
    "",
    "2.2 Assign an owner",
    "Pick the officer with the lightest queue. The owner",
    "confirms the assignment in the queue list; the requester",
    "sees the owner name and the expected finish time on the",
    "status page.",
    "",
    "2.3 Close the request",
    "The owner records the result, attaches the check sheet",
    "number and asks the visitor to confirm. Confirmed requests",
    "move to the archive after seven days without further",
    "action.",
    "",
    "2.4 Escalation",
    "If a request is still open after two working days the desk",
    "lead reviews it, adds a note and calls the visitor the same",
    "morning.",
    "",
    "END OF SECTION TWO",
)

PAGE_3_TITLE = "DUTY LOG EXTRACT"

PAGE_3_ROWS: list[Row] = _rows(
    "SHIFT LOG 2024 0417",
    "This page was photographed at a slight angle to test deskew.",
    "Each row of the log records one accepted request, written by",
    "the officer on duty at the time of acceptance.",
    "",
    "3.1 Morning shift",
    "The morning officer accepted two requests before noon and",
    "closed both of them the same day. The check sheet number",
    "was written on the log row next to each request.",
    "",
    "3.2 Afternoon shift",
    "The afternoon officer accepted one request that stayed open",
    "until the evening. The desk lead reviewed it the next",
    "morning and confirmed the result with the visitor.",
    "",
    "Note: codes are sequential and never reused in the same year.",
)
