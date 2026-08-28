-- Migration for an ALREADY-POPULATED bank_employees table.
--
-- Cannot add email as NOT NULL UNIQUE in one step: MySQL would backfill
-- the same default value into all 60 existing rows, instantly violating
-- the UNIQUE constraint being added in that same statement. Sequenced
-- in 3 steps instead, relying on generate_synthetic_data.py's EXISTING
-- behavior (TRUNCATE + full regenerate, not incremental) to naturally
-- populate real, unique emails before the constraint gets tightened.
--
-- Run in this exact order:

-- Step 1: add both columns, but email starts NULLABLE with no UNIQUE
-- constraint yet -- safe against the existing 60 rows regardless of
-- their current content. account_status is safe to add directly as
-- NOT NULL DEFAULT 'active' -- MySQL backfills 'active' into every
-- existing row automatically, no uniqueness concern.
ALTER TABLE bank_employees
    ADD COLUMN email VARCHAR(255) NULL,
    ADD COLUMN account_status ENUM('active', 'disabled') NOT NULL DEFAULT 'active';

-- Step 2 (run OUTSIDE this SQL file): re-run the updated
-- generate_synthetic_data.py. Its generate_bank_employees() function
-- already TRUNCATEs and fully regenerates all 60 rows -- this naturally
-- populates real, unique emails for every row.
--
--     python scripts/generate_synthetic_data.py

-- Step 3: NOW safe to tighten the constraint, since every row has a
-- real, unique email from step 2.
ALTER TABLE bank_employees
    MODIFY COLUMN email VARCHAR(255) NOT NULL,
    ADD UNIQUE KEY uq_bank_employees_email (email);
