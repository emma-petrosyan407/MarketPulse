--
-- PostgreSQL database dump
--

\restrict HNXhjJfR8aLwV5zWDim68R5yX4Jsbs1lUq5MdWtm8BTR28Ja7hQnXAkOhnWC41h

-- Dumped from database version 18.7 (Postgres.app)
-- Dumped by pg_dump version 18.7 (Postgres.app)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: audit; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA audit;


--
-- Name: SCHEMA audit; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON SCHEMA audit IS 'Data quality checks and ETL monitoring';


--
-- Name: core; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA core;


--
-- Name: SCHEMA core; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON SCHEMA core IS 'Validated and transformed data';


--
-- Name: mart; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA mart;


--
-- Name: SCHEMA mart; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON SCHEMA mart IS 'Business analytics and decision intelligence';


--
-- Name: raw; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA raw;


--
-- Name: SCHEMA raw; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON SCHEMA raw IS 'Original source data';


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: data_anomalies; Type: TABLE; Schema: audit; Owner: -
--

CREATE TABLE audit.data_anomalies (
    anomaly_id bigint NOT NULL,
    run_id bigint NOT NULL,
    table_name text NOT NULL,
    anomaly_type text NOT NULL,
    record_key jsonb,
    severity text NOT NULL,
    description text,
    detected_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT data_anomalies_severity_check CHECK ((severity = ANY (ARRAY['LOW'::text, 'MEDIUM'::text, 'HIGH'::text, 'CRITICAL'::text])))
);


--
-- Name: data_anomalies_anomaly_id_seq; Type: SEQUENCE; Schema: audit; Owner: -
--

ALTER TABLE audit.data_anomalies ALTER COLUMN anomaly_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME audit.data_anomalies_anomaly_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: etl_runs; Type: TABLE; Schema: audit; Owner: -
--

CREATE TABLE audit.etl_runs (
    run_id bigint NOT NULL,
    pipeline_name text NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    status text DEFAULT 'RUNNING'::text NOT NULL,
    error_message text,
    CONSTRAINT etl_runs_check CHECK ((finished_at >= started_at)),
    CONSTRAINT etl_runs_status_check CHECK ((status = ANY (ARRAY['RUNNING'::text, 'SUCCESS'::text, 'FAILED'::text])))
);


--
-- Name: etl_runs_run_id_seq; Type: SEQUENCE; Schema: audit; Owner: -
--

ALTER TABLE audit.etl_runs ALTER COLUMN run_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME audit.etl_runs_run_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: quality_checks; Type: TABLE; Schema: audit; Owner: -
--

CREATE TABLE audit.quality_checks (
    check_id bigint NOT NULL,
    run_id bigint NOT NULL,
    table_name text NOT NULL,
    check_name text NOT NULL,
    checked_at timestamp with time zone DEFAULT now() NOT NULL,
    status text NOT NULL,
    affected_rows bigint,
    details jsonb,
    CONSTRAINT quality_checks_affected_rows_check CHECK ((affected_rows >= 0)),
    CONSTRAINT quality_checks_status_check CHECK ((status = ANY (ARRAY['PASS'::text, 'WARNING'::text, 'FAIL'::text])))
);


--
-- Name: quality_checks_check_id_seq; Type: SEQUENCE; Schema: audit; Owner: -
--

ALTER TABLE audit.quality_checks ALTER COLUMN check_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME audit.quality_checks_check_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: categories; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.categories (
    product_category_name text NOT NULL,
    product_category_name_english text
);


--
-- Name: customers; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.customers (
    customer_id text NOT NULL,
    customer_unique_id text NOT NULL,
    customer_zip_code_prefix text,
    customer_city text,
    customer_state text
);


--
-- Name: geolocation_zip; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.geolocation_zip (
    zip_code_prefix text NOT NULL,
    state text NOT NULL,
    latitude double precision,
    longitude double precision,
    source_row_count integer NOT NULL,
    valid_point_count integer NOT NULL,
    CONSTRAINT geolocation_zip_check CHECK (((valid_point_count >= 0) AND (valid_point_count <= source_row_count))),
    CONSTRAINT geolocation_zip_latitude_check CHECK (((latitude >= ('-90'::integer)::double precision) AND (latitude <= (90)::double precision))),
    CONSTRAINT geolocation_zip_longitude_check CHECK (((longitude >= ('-180'::integer)::double precision) AND (longitude <= (180)::double precision))),
    CONSTRAINT geolocation_zip_source_row_count_check CHECK ((source_row_count > 0))
);


--
-- Name: order_items; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.order_items (
    order_id text NOT NULL,
    order_item_id integer NOT NULL,
    product_id text NOT NULL,
    seller_id text NOT NULL,
    shipping_limit_date timestamp without time zone,
    price numeric(14,2) NOT NULL,
    freight_value numeric(14,2) NOT NULL,
    CONSTRAINT order_items_freight_value_check CHECK ((freight_value >= (0)::numeric)),
    CONSTRAINT order_items_price_check CHECK ((price >= (0)::numeric))
);


--
-- Name: orders; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.orders (
    order_id text NOT NULL,
    customer_id text NOT NULL,
    order_status text NOT NULL,
    order_purchase_timestamp timestamp without time zone NOT NULL,
    order_approved_at timestamp without time zone,
    order_delivered_carrier_date timestamp without time zone,
    order_delivered_customer_date timestamp without time zone,
    order_estimated_delivery_date timestamp without time zone
);


--
-- Name: payments; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.payments (
    order_id text NOT NULL,
    payment_sequential integer NOT NULL,
    payment_type text NOT NULL,
    payment_installments integer,
    payment_value numeric(14,2) NOT NULL,
    CONSTRAINT payments_payment_value_check CHECK ((payment_value >= (0)::numeric))
);


--
-- Name: products; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.products (
    product_id text NOT NULL,
    product_category_name text,
    product_name_length integer,
    product_description_length integer,
    product_photos_qty integer,
    product_weight_g numeric,
    product_length_cm numeric,
    product_height_cm numeric,
    product_width_cm numeric
);


--
-- Name: reviews; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.reviews (
    review_id text NOT NULL,
    order_id text NOT NULL,
    review_score smallint NOT NULL,
    review_comment_title text,
    review_comment_message text,
    review_creation_date timestamp without time zone,
    review_answer_timestamp timestamp without time zone,
    CONSTRAINT reviews_review_score_check CHECK (((review_score >= 1) AND (review_score <= 5)))
);


--
-- Name: sellers; Type: TABLE; Schema: core; Owner: -
--

CREATE TABLE core.sellers (
    seller_id text NOT NULL,
    seller_zip_code_prefix text,
    seller_city text,
    seller_state text
);


--
-- Name: categories; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.categories (
    product_category_name text,
    product_category_name_english text
);


--
-- Name: customers; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.customers (
    customer_id text,
    customer_unique_id text,
    customer_zip_code_prefix text,
    customer_city text,
    customer_state text
);


--
-- Name: geolocation; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.geolocation (
    geolocation_zip_code_prefix text,
    geolocation_lat text,
    geolocation_lng text,
    geolocation_city text,
    geolocation_state text
);


--
-- Name: order_items; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.order_items (
    order_id text,
    order_item_id text,
    product_id text,
    seller_id text,
    shipping_limit_date text,
    price text,
    freight_value text
);


--
-- Name: orders; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.orders (
    order_id text,
    customer_id text,
    order_status text,
    order_purchase_timestamp text,
    order_approved_at text,
    order_delivered_carrier_date text,
    order_delivered_customer_date text,
    order_estimated_delivery_date text
);


--
-- Name: payments; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.payments (
    order_id text,
    payment_sequential text,
    payment_type text,
    payment_installments text,
    payment_value text
);


--
-- Name: products; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.products (
    product_id text,
    product_category_name text,
    product_name_lenght text,
    product_description_lenght text,
    product_photos_qty text,
    product_weight_g text,
    product_length_cm text,
    product_height_cm text,
    product_width_cm text
);


--
-- Name: reviews; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.reviews (
    review_id text,
    order_id text,
    review_score text,
    review_comment_title text,
    review_comment_message text,
    review_creation_date text,
    review_answer_timestamp text
);


--
-- Name: sellers; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.sellers (
    seller_id text,
    seller_zip_code_prefix text,
    seller_city text,
    seller_state text
);


--
-- Name: data_anomalies data_anomalies_pkey; Type: CONSTRAINT; Schema: audit; Owner: -
--

ALTER TABLE ONLY audit.data_anomalies
    ADD CONSTRAINT data_anomalies_pkey PRIMARY KEY (anomaly_id);


--
-- Name: etl_runs etl_runs_pkey; Type: CONSTRAINT; Schema: audit; Owner: -
--

ALTER TABLE ONLY audit.etl_runs
    ADD CONSTRAINT etl_runs_pkey PRIMARY KEY (run_id);


--
-- Name: quality_checks quality_checks_pkey; Type: CONSTRAINT; Schema: audit; Owner: -
--

ALTER TABLE ONLY audit.quality_checks
    ADD CONSTRAINT quality_checks_pkey PRIMARY KEY (check_id);


--
-- Name: categories categories_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.categories
    ADD CONSTRAINT categories_pkey PRIMARY KEY (product_category_name);


--
-- Name: customers customers_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.customers
    ADD CONSTRAINT customers_pkey PRIMARY KEY (customer_id);


--
-- Name: geolocation_zip geolocation_zip_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.geolocation_zip
    ADD CONSTRAINT geolocation_zip_pkey PRIMARY KEY (zip_code_prefix, state);


--
-- Name: order_items order_items_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.order_items
    ADD CONSTRAINT order_items_pkey PRIMARY KEY (order_id, order_item_id);


--
-- Name: orders orders_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.orders
    ADD CONSTRAINT orders_pkey PRIMARY KEY (order_id);


--
-- Name: payments payments_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.payments
    ADD CONSTRAINT payments_pkey PRIMARY KEY (order_id, payment_sequential);


--
-- Name: products products_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.products
    ADD CONSTRAINT products_pkey PRIMARY KEY (product_id);


--
-- Name: reviews reviews_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.reviews
    ADD CONSTRAINT reviews_pkey PRIMARY KEY (review_id, order_id);


--
-- Name: sellers sellers_pkey; Type: CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.sellers
    ADD CONSTRAINT sellers_pkey PRIMARY KEY (seller_id);


--
-- Name: idx_mp_anomalies_run_id; Type: INDEX; Schema: audit; Owner: -
--

CREATE INDEX idx_mp_anomalies_run_id ON audit.data_anomalies USING btree (run_id);


--
-- Name: idx_mp_quality_checks_run_id; Type: INDEX; Schema: audit; Owner: -
--

CREATE INDEX idx_mp_quality_checks_run_id ON audit.quality_checks USING btree (run_id);


--
-- Name: idx_mp_customers_unique_id; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_customers_unique_id ON core.customers USING btree (customer_unique_id);


--
-- Name: idx_mp_items_product_id; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_items_product_id ON core.order_items USING btree (product_id);


--
-- Name: idx_mp_items_seller_id; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_items_seller_id ON core.order_items USING btree (seller_id);


--
-- Name: idx_mp_orders_customer_id; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_orders_customer_id ON core.orders USING btree (customer_id);


--
-- Name: idx_mp_orders_purchase_date; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_orders_purchase_date ON core.orders USING btree (order_purchase_timestamp);


--
-- Name: idx_mp_products_category; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_products_category ON core.products USING btree (product_category_name);


--
-- Name: idx_mp_reviews_order_id; Type: INDEX; Schema: core; Owner: -
--

CREATE INDEX idx_mp_reviews_order_id ON core.reviews USING btree (order_id);


--
-- Name: data_anomalies data_anomalies_run_id_fkey; Type: FK CONSTRAINT; Schema: audit; Owner: -
--

ALTER TABLE ONLY audit.data_anomalies
    ADD CONSTRAINT data_anomalies_run_id_fkey FOREIGN KEY (run_id) REFERENCES audit.etl_runs(run_id);


--
-- Name: quality_checks quality_checks_run_id_fkey; Type: FK CONSTRAINT; Schema: audit; Owner: -
--

ALTER TABLE ONLY audit.quality_checks
    ADD CONSTRAINT quality_checks_run_id_fkey FOREIGN KEY (run_id) REFERENCES audit.etl_runs(run_id);


--
-- Name: order_items order_items_order_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.order_items
    ADD CONSTRAINT order_items_order_id_fkey FOREIGN KEY (order_id) REFERENCES core.orders(order_id);


--
-- Name: order_items order_items_product_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.order_items
    ADD CONSTRAINT order_items_product_id_fkey FOREIGN KEY (product_id) REFERENCES core.products(product_id);


--
-- Name: order_items order_items_seller_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.order_items
    ADD CONSTRAINT order_items_seller_id_fkey FOREIGN KEY (seller_id) REFERENCES core.sellers(seller_id);


--
-- Name: orders orders_customer_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.orders
    ADD CONSTRAINT orders_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES core.customers(customer_id);


--
-- Name: payments payments_order_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.payments
    ADD CONSTRAINT payments_order_id_fkey FOREIGN KEY (order_id) REFERENCES core.orders(order_id);


--
-- Name: products products_product_category_name_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.products
    ADD CONSTRAINT products_product_category_name_fkey FOREIGN KEY (product_category_name) REFERENCES core.categories(product_category_name);


--
-- Name: reviews reviews_order_id_fkey; Type: FK CONSTRAINT; Schema: core; Owner: -
--

ALTER TABLE ONLY core.reviews
    ADD CONSTRAINT reviews_order_id_fkey FOREIGN KEY (order_id) REFERENCES core.orders(order_id);


--
-- PostgreSQL database dump complete
--

\unrestrict HNXhjJfR8aLwV5zWDim68R5yX4Jsbs1lUq5MdWtm8BTR28Ja7hQnXAkOhnWC41h

