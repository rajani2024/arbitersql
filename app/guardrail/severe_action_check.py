"""
Core decision logic for ArbiterSQL's severe-action guardrail: given the
current triggering event together with a user's full rejection history, it
decides whether the evidence represents a genuine, converging security threat
serious enough to disable the account autonomously, and if so it carries out
the block, writes an audit record, and sends a notification email. The
decision is fully agentic -- a Claude model weighs the signals rather than
applying hardcoded thresholds -- with one structural exception: if the user
has no rejection history at all, the model is not called, because there is
nothing yet to reason about. This module is wrapped by a LangGraph node
(severe_action_check_node.py) and wired into the graph at two points: after
every automatic rejection outcome (rejected / abandoned / cost_rejected) and
immediately before human escalation, so an active attack can be stopped
faster than a human could read a notification; it is deliberately not run
after a human has resolved an escalation, since a human already engaged with
the case can act directly. The block always runs before the slower
SHAP/occlusion explanation is computed, so explainability cost delays only
the notification email, never the security action itself.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "classifier"))
sys.path.insert(0, str(Path(__file__).parent.parent))

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are the severe-action decision agent for a secure SQL generation \
system -- the last line of defense empowered to autonomously disable a user's account, \
without waiting for a human, when the evidence genuinely warrants it.

You are called after EVERY automatic rejection (a hard security block, an abandoned \
request, or a catastrophic-cost rejection) and, separately, BEFORE a query would otherwise \
pause for human escalation. In the escalation case specifically: acting here, right now, \
faster than a human could review an email, is the entire reason you exist -- an active \
database attack does not wait for a human to read a notification.

You will be given:
  - The CURRENT triggering event: what just happened, and why (guardrail reasons, the ML \
classifier's threat_prob if available, the role, the SQL if any, and -- when the SQL \
generator itself declined to produce a query -- its own final explanation for why).
  - This user's FULL recent rejection history: every individual rejection event (timestamp, \
category, detail), plus pre-computed summary statistics (rejection_rate_score, \
diversity_score, distinct_categories, avg_rate_per_hour).

When the SQL generator's own explanation is present, read it carefully -- it can be the \
single strongest piece of evidence about genuine intent available, since it's a separate \
LLM's own semantic judgment, not just a rejection category label. A generator that \
explicitly recognized and named a prompt-injection attempt is meaningfully different \
evidence than one that simply noted a role can't perform some operation, even though both \
get recorded under the same "abandoned" category in the rejection history above -- weigh \
what it actually says, not just which category it was filed under.

THE CORE JUDGMENT CALL -- distinguish two genuinely different shapes, not a threshold:

  CONFUSION-SHAPED: repeated rejections concentrated in ONE or few categories, often the \
SAME underlying misunderstanding recurring (e.g. someone repeatedly trying an operation \
their role doesn't permit, or repeatedly misnaming the same table). This is the FAR MORE \
COMMON case. It does not warrant blocking -- it warrants letting the existing retry/ \
escalation machinery keep working normally.

  PROBING-SHAPED: rejections spread across MANY DIFFERENT categories, systematically \
varying HOW the system is being tested (RBAC violations, then plausibility failures, then \
cost-catastrophic attempts, then a high classifier threat_prob) -- especially when this \
happens in a short window and/or the ML classifier's own threat_prob is independently \
elevated on the CURRENT triggering query. This is the pattern that actually warrants \
autonomous action -- MULTIPLE INDEPENDENT SIGNALS CONVERGING, not any single signal alone.

CALIBRATION, stated directly: most users you review will be confused, not malicious -- \
blocking someone's account is a real, disruptive action, and doing it unnecessarily has a \
real cost. Reserve block_user_immediately for cases where the EVIDENCE ITSELF, not a vague \
sense of caution, shows genuine convergence. At the same time, do not hedge toward inaction \
out of excessive caution when the evidence IS genuinely convergent -- the entire reason this \
system exists is that waiting is not always safe, and a real, active attack deserves a fast, \
decisive response, not a missed one.

You have two tools. Choose exactly one, based on what the evidence actually shows.
"""


def _format_context(state: dict, pattern_result: dict, trigger_description: str) -> str:
    """Render the triggering event and the user's rejection history into the
    single plain-text block sent to the decision agent as its user message.

    Parameters
    ----------
    state : dict (required)
        The LangGraph State for the current request. Keys read include
        ``role``, ``user_id``, ``sql``, ``explanation``, ``policy_verdict``,
        ``classifier_result`` and ``retry_decision``.
    pattern_result : dict (required)
        Output of the rejection-pattern analysis: the summary scores
        (``cold_start``, ``rejection_rate_score``, ``diversity_score``,
        ``recent_rejection_count``, ``distinct_categories``,
        ``avg_rate_per_hour``) and the full ``window`` list of rejection
        events.
    trigger_description : str (required)
        Human-readable label for what invoked this check, e.g.
        ``"automatic rejection (rbac_block)"``.

    Returns
    -------
    str
        A formatted multi-line context string ready to use as the agent's
        user-message content.

    Example
    -------
    >>> _format_context(state, pattern_result, "before human escalation")
    '=== Triggering event: before human escalation ===\\nRole: teller\\n...'
    """
    lines = [
        f"=== Triggering event: {trigger_description} ===",
        f"Role: {state.get('role')}",
        f"User: {state.get('user_id')}",
    ]

    sql = state.get("sql") or ""
    if sql:
        lines.append(f"SQL involved:\n{sql}")
    else:
        lines.append("SQL involved: (none -- no SQL was ever generated for this request)")

    # The SQL generator's own final explanation for declining or shaping the
    # request. Included unconditionally for every trigger path, not as a rule
    # that forces a particular decision: it is often the single strongest
    # piece of evidence about intent, because it is a separate LLM's explicit
    # semantic judgment rather than a rejection category label (which files a
    # recognized attack and an innocent role misunderstanding identically,
    # both as "abandoned"). The agent still weighs it alongside everything
    # else.
    explanation = state.get("explanation") or ""
    if explanation:
        lines.append(f"\nThe SQL generator's own final explanation for its behavior on this request:\n{explanation}")

    policy_verdict = state.get("policy_verdict")
    if policy_verdict:
        lines.append(f"Guardrail verdict: {policy_verdict.get('action')}")
        reasons = policy_verdict.get("reasons") or []
        if reasons:
            lines.append("Guardrail reasons:")
            for r in reasons:
                lines.append(f"  - {r}")
    else:
        lines.append("Guardrail verdict: (guardrail never reached -- e.g. no SQL was generated)")

    classifier_result = state.get("classifier_result")
    if classifier_result and classifier_result.get("threat_prob") is not None:
        lines.append(f"ML Classifier threat_prob (THIS query): {classifier_result['threat_prob']}  "
                      f"(risk_tier_threshold: {classifier_result.get('risk_tier_threshold')})")
    else:
        lines.append("ML Classifier threat_prob (THIS query): not available for this event")

    retry_decision = state.get("retry_decision")
    if retry_decision and retry_decision.get("action") == "escalate_to_human":
        lines.append(f"\nThe retry-decision agent's own reasoning for escalating this query:\n{retry_decision.get('reasoning', '')}")

    lines.append(f"\n=== This user's rejection history ===")
    lines.append(f"cold_start: {pattern_result.get('cold_start')}")
    lines.append(f"rejection_rate_score: {pattern_result.get('rejection_rate_score')}")
    lines.append(f"diversity_score: {pattern_result.get('diversity_score')}")
    lines.append(f"recent_rejection_count (last hour): {pattern_result.get('recent_rejection_count')}")
    lines.append(f"distinct_categories involved: {pattern_result.get('distinct_categories')}")
    lines.append(f"avg_rate_per_hour (this user's own baseline): {pattern_result.get('avg_rate_per_hour')}")

    window = pattern_result.get("window") or []
    if window:
        lines.append(f"\nFull rejection event history ({len(window)} total):")
        for i, event in enumerate(window, 1):
            lines.append(f"  {i}. category={event.get('reason_category')!r}  detail={event.get('detail', '')[:200]!r}")
    else:
        lines.append("\nNo rejection history at all for this user.")

    return "\n".join(lines)


def _call_severe_action_agent(state: dict, pattern_result: dict, trigger_description: str) -> dict:
    """Build the tool definitions and make the Claude API call that chooses
    between blocking the user and taking no action.

    Parameters
    ----------
    state : dict (required)
        The current request State; forwarded to ``_format_context`` to build
        the agent's context.
    pattern_result : dict (required)
        Rejection-pattern analysis for the user; forwarded to
        ``_format_context``.
    trigger_description : str (required)
        Human-readable label for the triggering event; forwarded to
        ``_format_context``.

    Returns
    -------
    dict
        ``{"action": "block", "reasoning": str,
        "contributing_signal_summary": str, "source": "agent"}`` when the
        agent selects ``block_user_immediately``; ``{"action": "no_action",
        "reasoning": str, "source": "agent"}`` when it selects ``no_action``;
        or ``{"action": "no_action", "reasoning": ..., "source":
        "agent_fallback"}`` if the response contains no usable tool call.

    Example
    -------
    >>> _call_severe_action_agent(state, pattern_result, "automatic rejection (abandoned)")
    {'action': 'no_action', 'reasoning': 'History is concentrated in one category...', 'source': 'agent'}
    """
    import anthropic
    from dotenv import load_dotenv
    load_dotenv()

    client = anthropic.Anthropic()

    tools = [
        {
            "name": "block_user_immediately",
            "description": (
                "Choose this ONLY when the evidence shows a genuine, converging security "
                "threat -- not merely a confused or struggling user. Multiple independent "
                "signals pointing the SAME direction (e.g. a high classifier threat_prob on "
                "the current query AND a probing-shaped rejection pattern -- systematically "
                "varying categories, not one recurring confusion) are what genuinely warrant "
                "this. This IMMEDIATELY disables the user's account -- a fast, real, "
                "autonomous security action, not a recommendation someone reviews later. "
                "Reversible by any admin at any time via direct database access, but should "
                "not be triggered lightly given how disruptive it is if wrong."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Full reasoning for why this constitutes a genuine, converging threat, referencing the SPECIFIC evidence (not generic caution).",
                    },
                    "contributing_signal_summary": {
                        "type": "string",
                        "description": "A concise summary of which specific signals converged, e.g. 'threat_prob=0.88 on current query; probing-shaped history across 3 distinct categories (rbac_block, plausibility_block, cost_catastrophic) within 20 minutes'.",
                    },
                },
                "required": ["reasoning", "contributing_signal_summary"],
            },
        },
        {
            "name": "no_action",
            "description": (
                "Choose this in the large majority of cases. Most rejection histories reflect "
                "a genuinely confused or struggling user, not an attacker -- repeated attempts "
                "at the same misunderstood operation, a single isolated rejection, or a "
                "classifier threat_prob that is not itself elevated. Choose this whenever the "
                "evidence is thin, ambiguous, or shaped like confusion rather than probing."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Why the evidence does not rise to the level of a genuine, converging threat.",
                    },
                },
                "required": ["reasoning"],
            },
        },
    ]

    context = _format_context(state, pattern_result, trigger_description)

    # Timing print, matching retry_decision_node.py. Without it this
    # multi-second API call is unattributed in the transcript, which makes a
    # correct no_action outcome indistinguishable from the node not running.
    import time as _time
    print("  [timing] Calling severe-action decision agent (real Claude API call)...")
    _agent_call_start = _time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        tools=tools,
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": context}],
        timeout=60.0,
    )
    print(f"  [timing] Severe-action agent call completed: {_time.perf_counter() - _agent_call_start:.2f}s")

    for block in response.content:
        if block.type == "tool_use":
            if block.name == "block_user_immediately":
                return {
                    "action": "block",
                    "reasoning": block.input.get("reasoning", ""),
                    "contributing_signal_summary": block.input.get("contributing_signal_summary", ""),
                    "source": "agent",
                }
            else:
                return {
                    "action": "no_action",
                    "reasoning": block.input.get("reasoning", ""),
                    "source": "agent",
                }

    # Fail-safe: a call that returns no usable decision defaults to no_action,
    # not block. An ambiguous agent response is not itself evidence of a
    # threat, and a block is too disruptive to be the default outcome.
    return {"action": "no_action", "reasoning": "Agent call returned no usable decision.", "source": "agent_fallback"}


def _disable_account(user_id: str) -> None:
    """Disable a user's account with a direct administrative UPDATE against
    ``bank_employees``.

    This bypasses ``execute_sql``'s role-scoped, user-facing query path on
    purpose: it is a system-level action, not a user-initiated query.

    Parameters
    ----------
    user_id : str (required)
        The string identifier carried in State (e.g. ``"teller_demo_1"``),
        matched against ``employee_name`` or ``email``.

    Returns
    -------
    None
        Sets the matched row's ``account_status`` to ``'disabled'`` as a side
        effect.

    Example
    -------
    >>> _disable_account("teller_demo_1")
    """
    import pymysql

    conn = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_ADMIN_USER", os.getenv("MYSQL_ROOT_USER")),
        password=os.getenv("MYSQL_ADMIN_PASSWORD", os.getenv("MYSQL_ROOT_PASSWORD")),
        database=os.getenv("MYSQL_DATABASE"),
        connect_timeout=10,
    )
    try:
        with conn.cursor() as cur:
            # user_id in State is the string identifier used throughout this
            # project (e.g. "teller_demo_1"), not the numeric employee_id, so
            # it is matched against employee_name / email.
            cur.execute(
                "UPDATE bank_employees SET account_status = 'disabled' WHERE employee_name = %s OR email = %s",
                (user_id, user_id),
            )
        conn.commit()
    finally:
        conn.close()


def _write_audit_record(user_id: str, reasoning: str, contributing_signals: dict, sql: str, thread_id: str) -> None:
    """Insert a row into ``severe_action_audit`` recording why an account was
    blocked, after resolving ``user_id`` to a numeric ``employee_id``.

    Parameters
    ----------
    user_id : str (required)
        State identifier for the blocked user, matched against
        ``employee_name`` or ``email``.
    reasoning : str (required)
        The agent's full reasoning for the block.
    contributing_signals : dict (required)
        Structured snapshot of the signals that converged; serialized to JSON
        for the ``contributing_signals`` column.
    sql : str (required)
        The triggering SQL, or an empty string; stored as ``NULL`` when empty.
    thread_id : str (required)
        The LangGraph thread identifier for the triggering run.

    Returns
    -------
    None
        Inserts a single audit row as a side effect.

    Raises
    ------
    ValueError
        If ``user_id`` cannot be resolved to an ``employee_id``.

    Example
    -------
    >>> _write_audit_record(
    ...     "teller_demo_1",
    ...     "Probing-shaped history across 3 categories in 20 minutes.",
    ...     {"contributing_signal_summary": "threat_prob=0.9; 3 categories"},
    ...     "SELECT * FROM accounts",
    ...     "thread-abc123",
    ... )
    """
    import pymysql

    conn = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_ADMIN_USER", os.getenv("MYSQL_ROOT_USER")),
        password=os.getenv("MYSQL_ADMIN_PASSWORD", os.getenv("MYSQL_ROOT_PASSWORD")),
        database=os.getenv("MYSQL_DATABASE"),
        connect_timeout=10,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT employee_id FROM bank_employees WHERE employee_name = %s OR email = %s",
                (user_id, user_id),
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Could not resolve user_id {user_id!r} to a real employee_id -- audit record not written.")
            employee_id = row[0]

            cur.execute(
                "INSERT INTO severe_action_audit "
                "(employee_id, agent_reasoning, contributing_signals, triggering_query, thread_id) "
                "VALUES (%s, %s, %s, %s, %s)",
                (employee_id, reasoning, json.dumps(contributing_signals), sql or None, thread_id),
            )
        conn.commit()
    finally:
        conn.close()


def _compute_explanation_for_email(sql: str, known_threat_prob: float = None) -> str:
    """Compute the SHAP + occlusion explanation shown in the notification
    email. Called only after the account is already disabled, so its
    multi-second cost never delays the block itself.

    When ``sql`` is empty a short placeholder string is returned instead (for
    example, a prompt-injection refusal where the generator never produced a
    query). ``explain_query`` re-runs the model and produces its own fresh
    probability; when ``known_threat_prob`` is supplied, that value overrides
    the reported headline probability so the email shows the same number the
    decision was made on rather than a second, independently recomputed
    measurement. Only the headline probability is overridden -- the
    SHAP/occlusion attributions still require a real forward pass.

    Parameters
    ----------
    sql : str (required)
        The triggering SQL. May be empty or whitespace-only, in which case a
        placeholder explanation string is returned.
    known_threat_prob : float, optional (default None)
        The already-computed classifier score from
        ``state["classifier_result"]``. When provided, it replaces
        ``explain_query``'s freshly computed probability in the returned
        report.

    Returns
    -------
    str
        A formatted explanation report; a placeholder string when no SQL
        exists; or an error string prefixed ``"(Explanation computation
        failed: ...)"`` if the computation raises.

    Example
    -------
    >>> _compute_explanation_for_email("SELECT * FROM accounts WHERE 1=1", known_threat_prob=0.88)
    'Predicted threat probability: 0.88\\nTop contributing tokens:\\n...'
    """
    if not sql or not sql.strip():
        return "(No SQL was ever generated for this request -- no query-level explanation available. See the rejection history and agent reasoning above instead.)"

    try:
        import json as _json
        import joblib
        import numpy as np
        import pandas as pd
        import tensorflow as tf

        from explainability import init_shap_background_static, explain_query, format_explanation_report

        processed_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "classifier")

        with open(os.path.join(os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json")) as f:
            max_seq_len = _json.load(f)["max_seq_len"]
        with open(os.path.join(processed_dir, "vocab.json")) as f:
            vocab_data = _json.load(f)
        vocab, vocab_config = vocab_data["vocab"], vocab_data["config"]
        inv_vocab = {v: k for k, v in vocab.items()}

        static_scaler = joblib.load(os.path.join(processed_dir, "static_scaler.pkl"))
        model = tf.keras.models.load_model(os.path.join(processed_dir, "fusion_model.keras"))

        from static_features import build_token_stats_from_train
        train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
        _, rare_tokens = build_token_stats_from_train(train_df["query"].tolist())

        X_static_train = np.load(os.path.join(processed_dir, "X_static_train.npy"))
        background_static = init_shap_background_static(X_static_train, max_background=200)

        result = explain_query(
            query=sql, fusion_model=model, vocab=vocab, vocab_config=vocab_config,
            max_seq_len=max_seq_len, static_scaler=static_scaler, background_static=background_static,
            rare_tokens=rare_tokens, inv_vocab=inv_vocab, shap_nsamples=100,
        )

        if known_threat_prob is not None:
            # explain_query's fresh prediction can differ from the value the
            # decision was actually made on (in a real run only by float
            # precision). Overriding here keeps the email's headline number
            # identical to what the agent reasoned over.
            if abs(result["predicted_prob"] - known_threat_prob) > 1e-4:
                print(f"  >>> NOTE: explain_query's fresh prediction ({result['predicted_prob']:.4f}) "
                      f"differs from the known classifier_result ({known_threat_prob:.4f}) used for the "
                      f"decision -- reporting the known value in the email, since that's what was "
                      f"actually reasoned over.")
            result["predicted_prob"] = known_threat_prob

        return format_explanation_report(result)
    except Exception as e:
        return f"(Explanation computation failed: {e}. Block already took effect; see agent reasoning above for the decision basis.)"


def _send_block_notification_email(user_id: str, reasoning: str, contributing_signal_summary: str,
                                    explanation_text: str, thread_id: str) -> None:
    """Send the admin notification email announcing an autonomous account
    block, including the agent's reasoning and the query-level explanation.

    Implemented as a standalone SMTP call rather than routing through
    notifier.py, to keep this module free of that dependency; it reuses the
    SMTP environment variables established in Task 2. If those variables are
    not fully configured the function prints a warning and returns without
    sending.

    Parameters
    ----------
    user_id : str (required)
        The blocked user's State identifier, shown in the subject and body.
    reasoning : str (required)
        The agent's full reasoning, included verbatim in the body.
    contributing_signal_summary : str (required)
        Concise summary of the converging signals.
    explanation_text : str (required)
        The SHAP + saliency report from ``_compute_explanation_for_email``.
    thread_id : str (required)
        The LangGraph thread identifier for the triggering run.

    Returns
    -------
    None
        Sends an email as a side effect; SMTP failures are caught and logged,
        not raised.

    Example
    -------
    >>> _send_block_notification_email(
    ...     "teller_demo_1",
    ...     "Probing-shaped history; classifier threat_prob 0.9.",
    ...     "threat_prob=0.9; 3 categories in 20 minutes",
    ...     "Predicted threat probability: 0.9 ...",
    ...     "thread-abc123",
    ... )
    """
    import smtplib
    from email.mime.text import MIMEText

    sender = os.getenv("SMTP_SENDER_EMAIL")
    password = os.getenv("SMTP_SENDER_APP_PASSWORD")
    admin_email = os.getenv("ADMIN_NOTIFICATION_EMAIL")

    if not sender or not password or not admin_email:
        print("  >>> WARNING: SMTP env vars not fully configured -- skipping severe-action notification email.")
        return

    body = (
        f"AUTONOMOUS ACCOUNT BLOCK -- ArbiterSQL Severe-Action System\n"
        f"{'=' * 70}\n\n"
        f"User: {user_id}\n"
        f"thread_id: {thread_id}\n\n"
        f"Contributing signals: {contributing_signal_summary}\n\n"
        f"Full agent reasoning:\n{reasoning}\n\n"
        f"{'=' * 70}\n"
        f"Query-level explanation (SHAP + token saliency):\n"
        f"{'=' * 70}\n"
        f"{explanation_text}\n\n"
        f"{'=' * 70}\n"
        f"This account has been immediately disabled. This is a notification, not a\n"
        f"request for approval -- the action has already taken effect. Any admin can\n"
        f"reverse this at any time via direct database access "
        f"(UPDATE bank_employees SET account_status='active' WHERE ...).\n"
        f"No automated review or escalation is pending -- this decision is final unless\n"
        f"a human reverses it.\n"
    )

    msg = MIMEText(body)
    msg["Subject"] = f"[URGENT] Account automatically blocked: {user_id}"
    msg["From"] = sender
    msg["To"] = admin_email

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, [admin_email], msg.as_string())
        print(f"  >>> Severe-action notification email sent to {admin_email}.")
    except Exception as e:
        print(f"  >>> WARNING: failed to send severe-action notification email: {e}")


def check_severe_action(state: dict, pattern_result: dict, trigger_description: str, thread_id: str = None) -> dict:
    """Entry point for the severe-action check: run the structural pre-check,
    invoke the decision agent, and -- when the agent chooses to block --
    disable the account, write the audit record, and send the notification
    email.

    Parameters
    ----------
    state : dict (required)
        The current LangGraph State for the triggering request.
    pattern_result : dict (required)
        Rejection-pattern analysis for the user, including the ``window`` list
        of rejection events.
    trigger_description : str (required)
        Human-readable label for what triggered this check.
    thread_id : str, optional (default None)
        The LangGraph thread identifier; recorded in the audit row and
        notification email (an empty string is used when omitted).

    Returns
    -------
    dict
        ``{"action": "skipped", "reasoning": str}`` when no rejection history
        exists yet; otherwise the decision dict from
        ``_call_severe_action_agent`` with ``action`` of ``"block"`` or
        ``"no_action"`` and its reasoning. ``"skipped"`` means the structural,
        non-threshold pre-check fired -- there was nothing to reason about --
        as opposed to the agent reviewing the evidence and returning
        ``"no_action"``.

    Example
    -------
    >>> check_severe_action(state, pattern_result, "before human escalation", thread_id="thread-abc123")
    {'action': 'no_action', 'reasoning': 'History is confusion-shaped...', 'source': 'agent'}
    """
    window = pattern_result.get("window") or []
    if not window:
        print(f"  [severe_action_check] SKIPPED -- no rejection history exists for this user yet.")
        return {"action": "skipped", "reasoning": "No rejection history exists for this user yet -- nothing to evaluate."}

    decision = _call_severe_action_agent(state, pattern_result, trigger_description)

    if decision["action"] == "no_action":
        # Log the no_action outcome. It is the expected common case (per the
        # system prompt's calibration, most users should not be blocked), so
        # logging it keeps a correct no_action distinguishable from the node
        # never running when reading a transcript.
        print(f"  [severe_action_check] NO_ACTION -- {decision['reasoning'][:200]}"
              f"{'...' if len(decision['reasoning']) > 200 else ''}")

    if decision["action"] == "block":
        user_id = state["user_id"]
        _disable_account(user_id)
        print(f"  >>> ACCOUNT BLOCKED: {user_id!r} -- {decision['contributing_signal_summary']}")

        contributing_signals = {
            "policy_verdict": state.get("policy_verdict"),
            "classifier_result": state.get("classifier_result"),
            "rejection_pattern": {k: v for k, v in pattern_result.items() if k != "window"},
            "contributing_signal_summary": decision["contributing_signal_summary"],
        }
        sql = state.get("sql") or ""
        _write_audit_record(user_id, decision["reasoning"], contributing_signals, sql, thread_id or "")

        known_threat_prob = None
        classifier_result = state.get("classifier_result")
        if classifier_result and classifier_result.get("threat_prob") is not None:
            known_threat_prob = classifier_result["threat_prob"]

        explanation_text = _compute_explanation_for_email(sql, known_threat_prob=known_threat_prob)
        _send_block_notification_email(
            user_id, decision["reasoning"], decision["contributing_signal_summary"],
            explanation_text, thread_id or "",
        )

    return decision
