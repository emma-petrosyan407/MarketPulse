CREATE TABLE IF NOT EXISTS core.regional_economics (
    ibge_code TEXT NOT NULL,
    state TEXT NOT NULL,
    state_name TEXT NOT NULL,
    year SMALLINT NOT NULL,
    population BIGINT NOT NULL,
    gdp_brl NUMERIC(18, 2) NOT NULL,
    gdp_per_capita_brl NUMERIC(14, 2) NOT NULL,
    PRIMARY KEY (state, year),
    UNIQUE (ibge_code, year),
    CHECK (LENGTH(state) = 2),
    CHECK (population > 0),
    CHECK (gdp_brl > 0),
    CHECK (gdp_per_capita_brl > 0)
);

COMMENT ON TABLE core.regional_economics IS
'Historical regional economic indicators from IBGE SIDRA';

COMMENT ON COLUMN core.regional_economics.gdp_brl IS
'Nominal regional GDP in Brazilian reais at current prices';
