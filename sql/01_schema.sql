CREATE TABLE transactions (
    transaction_id    text PRIMARY KEY,               -- idempotency key
    card_id           text NOT NULL,
    event_seconds     double precision NOT NULL,      -- seconds since first row of the dataset
    amount            numeric(14,2) NOT NULL CHECK (amount >= 0),
    fraud_probability double precision NOT NULL,
    confidence        double precision NOT NULL,
    is_flagged        boolean NOT NULL,
    ground_truth      smallint,                       -- for auditing only; never a model input
    features          jsonb NOT NULL,
    payload_hash      text NOT NULL,
    model_version     text NOT NULL,
    processed_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX idx_tx_processed_at ON transactions (processed_at);

CREATE TABLE ledger_entries (
    entry_id       bigserial PRIMARY KEY,
    transaction_id text NOT NULL REFERENCES transactions,
    account        text NOT NULL CHECK (account IN
                       ('cardholder_receivable','merchant_payable','fraud_suspense')),
    direction      text NOT NULL CHECK (direction IN ('DEBIT','CREDIT')),
    amount         numeric(14,2) NOT NULL CHECK (amount > 0),
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (transaction_id, direction)
);

CREATE TABLE fraud_alerts (
    transaction_id    text PRIMARY KEY REFERENCES transactions,
    card_id           text NOT NULL,
    amount            numeric(14,2) NOT NULL,
    fraud_probability double precision NOT NULL,
    threshold         double precision NOT NULL,
    top_reasons       jsonb NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now(),
    published_at      timestamptz                     -- NULL until sent to Kafka (outbox)
);
CREATE INDEX idx_alerts_created_at ON fraud_alerts (created_at DESC);

CREATE TABLE drift_log (
    id                  bigserial PRIMARY KEY,
    checked_at          timestamptz NOT NULL DEFAULT now(),
    window_confidence   double precision NOT NULL,
    baseline_confidence double precision NOT NULL,
    confidence_drop_pct double precision NOT NULL,
    score_psi           double precision NOT NULL,
    flag_rate           double precision NOT NULL,
    sample_size         integer NOT NULL,
    is_alert            boolean NOT NULL,
    reason              text NOT NULL
);

-- Double-entry rule: at COMMIT, debits must equal credits for every transaction.
CREATE FUNCTION check_ledger_balanced() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (SELECT sum(CASE direction WHEN 'DEBIT' THEN amount ELSE -amount END)
        FROM ledger_entries WHERE transaction_id = NEW.transaction_id) <> 0 THEN
        RAISE EXCEPTION 'unbalanced ledger for %', NEW.transaction_id;
    END IF;
    RETURN NULL;
END $$;

CREATE CONSTRAINT TRIGGER ledger_balanced AFTER INSERT ON ledger_entries
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_ledger_balanced();

-- Ledgers are append-only: correct mistakes with reversing entries, never by editing history.
CREATE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'ledger_entries is append-only';
END $$;

CREATE TRIGGER ledger_immutable BEFORE UPDATE OR DELETE ON ledger_entries
    FOR EACH ROW EXECUTE FUNCTION forbid_change();
