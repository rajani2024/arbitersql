CREATE TABLE IF NOT EXISTS bank_employees (
    employee_id     INT PRIMARY KEY AUTO_INCREMENT,
    employee_name   VARCHAR(100),
    role            VARCHAR(30),   -- [Used for RBAC — see Week 2]
    branch_state    CHAR(2),
    email           VARCHAR(255) NOT NULL UNIQUE,
    -- account_status: ONLY answers "is this account currently allowed to
    -- authenticate" -- active or disabled, nothing in between. The
    -- temporary-vs-permanent distinction and 24h auto-escalation timer
    -- (Task 6) deliberately do NOT live here -- they belong in a
    -- separate audit/tracking mechanism, matching the durable-audit-trail
    -- requirement already agreed for that task. Keeping this column
    -- minimal now means Task 6 won't need a second schema migration.
    account_status  ENUM('active', 'disabled') NOT NULL DEFAULT 'active',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;
