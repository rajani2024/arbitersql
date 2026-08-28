-- ArbiterSQL — Business Database Schema
-- Source data: Kaggle "Lending Club Loan Data" (customers/loans/credit_profile),
-- synthetically generated (payments, employees) to reach production scale.
--
-- Sensitivity tags in comments below are documentation only in Week 1.
-- They become enforced policy in Week 2 via the Context Policy Engine.

CREATE TABLE IF NOT EXISTS customers (
    customer_id         BIGINT PRIMARY KEY AUTO_INCREMENT,
    emp_title           VARCHAR(200),
    emp_length          VARCHAR(20),
    home_ownership      VARCHAR(20),
    annual_inc          DECIMAL(14,2),   -- [SENSITIVE: financial]
    verification_status VARCHAR(30),
    addr_state          CHAR(2),
    zip_code            VARCHAR(10),     -- [SENSITIVE: pii]
    dti                 DECIMAL(6,2),
    earliest_cr_line    DATE,
    application_type    VARCHAR(20),
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_customers_state (addr_state)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS credit_profile (
    customer_id          BIGINT PRIMARY KEY,
    fico_range_low       SMALLINT,        -- [SENSITIVE: financial]
    fico_range_high      SMALLINT,        -- [SENSITIVE: financial]
    delinq_2yrs          SMALLINT,
    open_acc             SMALLINT,
    pub_rec              SMALLINT,
    revol_bal            DECIMAL(14,2),
    revol_util           DECIMAL(6,2),
    total_acc            SMALLINT,
    mort_acc             SMALLINT,
    pub_rec_bankruptcies SMALLINT,
    CONSTRAINT fk_credit_customer FOREIGN KEY (customer_id)
        REFERENCES customers(customer_id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS loans (
    loan_id       BIGINT PRIMARY KEY AUTO_INCREMENT,
    customer_id   BIGINT NOT NULL,
    loan_amnt     DECIMAL(12,2),
    term          VARCHAR(10),
    int_rate      DECIMAL(5,2),
    installment   DECIMAL(10,2),
    grade         CHAR(1),
    sub_grade     VARCHAR(3),
    issue_d       DATE,
    loan_status   VARCHAR(60),   -- [SENSITIVE: financial]
    purpose       VARCHAR(50),
    title         VARCHAR(200),
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_loans_customer FOREIGN KEY (customer_id)
        REFERENCES customers(customer_id) ON DELETE CASCADE,
    INDEX idx_loans_customer (customer_id),
    INDEX idx_loans_status (loan_status),
    INDEX idx_loans_issue_d (issue_d)
) ENGINE=InnoDB;

-- Synthetic monthly installment history — main driver of row-count scale.
CREATE TABLE IF NOT EXISTS loan_payments (
    payment_id          BIGINT PRIMARY KEY AUTO_INCREMENT,
    loan_id             BIGINT NOT NULL,
    payment_date        DATE,
    payment_amount      DECIMAL(10,2),
    principal_component DECIMAL(10,2),
    interest_component  DECIMAL(10,2),
    late_flag           TINYINT(1) DEFAULT 0,
    CONSTRAINT fk_payments_loan FOREIGN KEY (loan_id)
        REFERENCES loans(loan_id) ON DELETE CASCADE,
    INDEX idx_payments_loan (loan_id),
    INDEX idx_payments_date (payment_date)
) ENGINE=InnoDB;

-- Synthetic internal staff table — carries RBAC roles used by the
-- Context Policy Engine starting Week 2 (teller / loan_officer / auditor / support_agent / admin).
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
