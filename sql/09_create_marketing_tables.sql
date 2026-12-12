-- MarketPulse 2.0
-- Marketing Funnel Database Architecture

CREATE TABLE IF NOT EXISTS raw.marketing_leads (
    mql_id TEXT,
    first_contact_date TEXT,
    landing_page_id TEXT,
    origin TEXT
);

CREATE TABLE IF NOT EXISTS raw.closed_deals (
    mql_id TEXT,
    seller_id TEXT,
    sdr_id TEXT,
    sr_id TEXT,
    won_date TEXT,
    business_segment TEXT,
    lead_type TEXT,
    lead_behaviour_profile TEXT,
    has_company TEXT,
    has_gtin TEXT,
    average_stock TEXT,
    business_type TEXT,
    declared_product_catalog_size TEXT,
    declared_monthly_revenue TEXT
);

CREATE TABLE IF NOT EXISTS core.marketing_leads (
    mql_id TEXT PRIMARY KEY,
    first_contact_date DATE NOT NULL,
    landing_page_id TEXT NOT NULL,
    origin TEXT
);

CREATE TABLE IF NOT EXISTS core.closed_deals (
    mql_id TEXT PRIMARY KEY
        REFERENCES core.marketing_leads(mql_id),
    seller_id TEXT NOT NULL UNIQUE,
    sdr_id TEXT NOT NULL,
    sr_id TEXT NOT NULL,
    won_date TIMESTAMP NOT NULL,
    business_segment TEXT,
    lead_type TEXT,
    lead_behaviour_profile TEXT,
    has_company TEXT,
    has_gtin TEXT,
    average_stock TEXT,
    business_type TEXT,
    declared_product_catalog_size TEXT,
    declared_monthly_revenue TEXT
);

CREATE INDEX IF NOT EXISTS idx_mp_leads_contact_date
ON core.marketing_leads(first_contact_date);

CREATE INDEX IF NOT EXISTS idx_mp_leads_origin
ON core.marketing_leads(origin);

CREATE INDEX IF NOT EXISTS idx_mp_deals_won_date
ON core.closed_deals(won_date);
