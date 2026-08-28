"""
notifier.py — sends a real email when a query pauses for human review.

Deliberately BEST-EFFORT and non-blocking: SMTP failure must NEVER break
the actual security mechanism. The pause (interrupt) and the tracking
record (escalation_tracker.py) are already complete and correct without
this succeeding -- this is a convenience notification layer on top, not
a dependency of the real mechanism. A caller should proceed identically
whether this returns True or False.

Pure notification, no action surface (per the design discussion) --
contains full details, but no clickable approve/reject links. The
actual authenticated decision happens through the outer application's
login-gated "Pending Escalations" page, which calls resolve_escalation()
-- exactly the same function this whole system already uses.

Requires 3 .env variables:
  SMTP_SENDER_EMAIL         -- a real Gmail address
  SMTP_SENDER_APP_PASSWORD  -- a Gmail APP PASSWORD (not the account
                                password -- requires 2FA enabled on the
                                sending account, then generating one at
                                https://myaccount.google.com/apppasswords)
  ADMIN_NOTIFICATION_EMAIL  -- where alerts go (a shared/team inbox in a
                                real deployment, not necessarily tied to
                                one specific reviewer)
"""

import os
import smtplib
from email.mime.text import MIMEText
from dotenv import load_dotenv

load_dotenv()

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587


def notify_escalation(thread_id: str, question: str, sql: str, role: str, user_id: str, reasoning: str) -> bool:
    """Returns True if the email was sent, False if it failed -- NEVER
    raises. Callers must proceed identically regardless of the result."""
    sender = os.getenv("SMTP_SENDER_EMAIL")
    password = os.getenv("SMTP_SENDER_APP_PASSWORD")
    recipient = os.getenv("ADMIN_NOTIFICATION_EMAIL")

    if not sender or not password or not recipient:
        print("  >>> Email notification skipped -- SMTP_SENDER_EMAIL / "
              "SMTP_SENDER_APP_PASSWORD / ADMIN_NOTIFICATION_EMAIL not "
              "fully configured in .env.")
        return False

    subject = f"[ArbiterSQL] Query flagged for human review -- {user_id}"
    body = (
        f"A query has been paused pending human review.\n\n"
        f"User: {user_id} (role: {role})\n"
        f"Question: {question}\n\n"
        f"Generated SQL:\n{sql}\n\n"
        f"Guardrail reasoning:\n{reasoning}\n\n"
        f"Thread ID: {thread_id}\n\n"
        f"Log in to the admin portal and navigate to Pending Escalations "
        f"to review and act on this request."
    )

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, [recipient], msg.as_string())
        print(f"  >>> Notification email sent to {recipient}.")
        return True
    except Exception as e:
        # Never raises -- a failed email must never break the actual
        # pause/tracking mechanism, which is already complete without it.
        print(f"  >>> Email notification FAILED (non-blocking, continuing anyway): {e}")
        return False


if __name__ == "__main__":
    print("=== Sending a real test notification email ===")
    success = notify_escalation(
        thread_id="test-thread-123",
        question="Show me all payment records alongside all customer records.",
        sql="SELECT * FROM loan_payments lp JOIN customers c ON l.customer_id = c.customer_id;",
        role="loan_officer",
        user_id="loan_officer_demo_1",
        reasoning="Test reasoning -- both provenance novelty and session anomaly are at maximum (1.0).",
    )
    print(f"\nnotify_escalation() returned: {success}")
    if not success:
        print("Check the printed reason above -- either .env isn't fully configured, "
              "or the SMTP call itself failed (check the error message).")
