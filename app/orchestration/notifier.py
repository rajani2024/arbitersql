"""
Sends a notification email when a query pauses for human review. It is
best-effort and non-blocking: an SMTP failure must never break the
security mechanism, since the pause and the tracking record are already
complete without it, and a caller proceeds identically whether the send
succeeds or fails. The email carries full details but no clickable
approve/reject links; the authenticated decision happens through the
outer application's login-gated "Pending Escalations" page.

Requires three .env variables:
  SMTP_SENDER_EMAIL         -- the sending Gmail address
  SMTP_SENDER_APP_PASSWORD  -- a Gmail app password (not the account
                                password; requires 2FA on the sending
                                account)
  ADMIN_NOTIFICATION_EMAIL  -- where alerts are sent (typically a shared
                                team inbox)
"""

import os
import smtplib
from email.mime.text import MIMEText
from dotenv import load_dotenv

load_dotenv()

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587


def notify_escalation(thread_id: str, question: str, sql: str, role: str, user_id: str, reasoning: str) -> bool:
    """Send the human-review notification email for a paused query.

    Parameters
    ----------
    thread_id : str (required)
        The graph execution's thread id, included in the body.
    question : str (required)
        The original natural-language question.
    sql : str (required)
        The SQL awaiting review.
    role : str (required)
        The requester's role.
    user_id : str (required)
        The requester's identifier.
    reasoning : str (required)
        Why the query was escalated.

    Returns
    -------
    bool
        ``True`` if the email was sent, ``False`` if it was skipped
        (missing config) or the send failed. Never raises.

    Example
    -------
    >>> notify_escalation("t-1", "How many customers?", "SELECT ...", "loan_officer", "u1", "novel access")
    True
    """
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
        # Swallowed: a failed email must not break the pause/tracking
        # mechanism, which is already complete without it.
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
