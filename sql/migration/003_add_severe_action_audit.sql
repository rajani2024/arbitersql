-- Task 6: severe-threat autonomous action -- durable audit trail.
--
-- Records WHAT the severe-action agent decided and WHY, WHEN it
-- happened -- nothing more. Deliberately does NOT track whether the
-- block is "still in effect" or "reversed" -- that would be a second,
-- easily-stale copy of a fact that already has exactly one source of
-- truth: bank_employees.account_status. Reversal happens via direct DB
-- access (no dedicated unblock script, by design -- out of scope), so
-- nothing would ever update a "reversed" flag stored here if we tried
-- to keep one -- it would silently drift from reality. Anything that
-- needs "is this currently blocked" should query account_status
-- directly, live, not trust a cached copy in this table.
--
-- contributing_signals is a real JSON column (not a prose blob) --
-- holds the structured evidence (policy_verdict, classifier_result,
-- rejection-pattern scores) the agent actually reasoned over, so this
-- is genuinely queryable later, not just a text dump.

CREATE TABLE IF NOT EXISTS severe_action_audit (
    audit_id              INT PRIMARY KEY AUTO_INCREMENT,
    employee_id           INT NOT NULL,
    blocked_at            TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    agent_reasoning       TEXT NOT NULL,
    contributing_signals  JSON NOT NULL,
    triggering_query      TEXT,
    thread_id             VARCHAR(64),
    FOREIGN KEY (employee_id) REFERENCES bank_employees(employee_id)
) ENGINE=InnoDB;
