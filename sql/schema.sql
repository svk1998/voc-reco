-- Tables owned by the recommendation service. Existing VoC tables are only read.
-- Run once:  mysql -u USER -p DB_NAME < sql/schema.sql

CREATE TABLE IF NOT EXISTS reco_voc (
  voc_id                VARCHAR(64)  NOT NULL PRIMARY KEY,
  created_at            DATETIME     NULL,
  year                  SMALLINT     NULL,
  product               VARCHAR(128) NULL,
  market                VARCHAR(64)  NULL,
  device_type           VARCHAR(128) NULL,
  app_version           VARCHAR(64)  NULL,
  os                    VARCHAR(64)  NULL,
  model                 VARCHAR(128) NULL,
  voc_summary           TEXT         NULL,
  cause_code            VARCHAR(64)  NULL,
  cause_label_conf      FLOAT        NULL,
  resolution_code       VARCHAR(64)  NULL,
  resolution_code_2     VARCHAR(64)  NULL,
  resolution_label_conf FLOAT        NULL,
  dup_group             VARCHAR(64)  NULL,
  split                 VARCHAR(8)   NULL,
  taxonomy_version      VARCHAR(16)  NULL,
  updated_at            TIMESTAMP    DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  KEY idx_cause (cause_code),
  KEY idx_product_market (product, market)
) DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS reco_taxonomy (
  kind             VARCHAR(16)  NOT NULL,          -- cause | resolution
  code             VARCHAR(64)  NOT NULL,
  category         VARCHAR(64)  NULL,
  name             VARCHAR(255) NULL,
  definition       TEXT         NULL,
  include_text     TEXT         NULL,
  exclude_text     TEXT         NULL,
  standard_steps   TEXT         NULL,              -- resolution codes only: internal steps
  customer_steps   TEXT         NULL,              -- resolution codes only: approved wording for customers
  owner_team       VARCHAR(128) NULL,
  n_rows           INT          NULL,
  taxonomy_version VARCHAR(16)  NOT NULL,
  PRIMARY KEY (kind, code, taxonomy_version)
) DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS reco_customer_steps (   -- optional product-specific customer steps
  resolution_code  VARCHAR(64)  NOT NULL,
  product          VARCHAR(128) NOT NULL DEFAULT '',  -- '' = any product
  customer_steps   TEXT         NOT NULL,
  PRIMARY KEY (resolution_code, product)
) DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS reco_playbook (
  id               BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
  level            VARCHAR(40)  NOT NULL,
  cause_code       VARCHAR(64)  NOT NULL,
  product          VARCHAR(128) NULL,
  market           VARCHAR(64)  NULL,
  resolution       VARCHAR(64)  NOT NULL,
  weighted_n       FLOAT        NOT NULL,
  n                INT          NOT NULL,
  support          FLOAT        NOT NULL,
  share            FLOAT        NOT NULL,
  last_seen_year   SMALLINT     NULL,
  example_ids      VARCHAR(255) NULL,
  taxonomy_version VARCHAR(16)  NULL,
  KEY idx_lookup (cause_code, level, product, market)
) DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS reco_predictions (
  id            BIGINT      NOT NULL AUTO_INCREMENT PRIMARY KEY,
  voc_id        VARCHAR(64) NULL,
  mode          VARCHAR(16) NULL,                  -- shadow | on
  request_json  JSON        NULL,
  response_json JSON        NULL,
  latency_ms    INT         NULL,
  created_at    TIMESTAMP   DEFAULT CURRENT_TIMESTAMP,
  KEY idx_voc (voc_id)
) DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS reco_feedback (
  id                    BIGINT      NOT NULL AUTO_INCREMENT PRIMARY KEY,
  voc_id                VARCHAR(64) NOT NULL,
  agent_action          VARCHAR(16) NOT NULL,      -- accept | modify | reject
  final_cause_code      VARCHAR(64) NULL,
  final_resolution_code VARCHAR(64) NULL,
  outcome               VARCHAR(32) NULL,          -- resolved | reopened | escalated
  agent_comment         TEXT        NULL,
  reply_action          VARCHAR(16) NULL,          -- sent_as_is | edited | not_sent
  final_reply           TEXT        NULL,          -- the text actually sent to the customer
  created_at            TIMESTAMP   DEFAULT CURRENT_TIMESTAMP,
  KEY idx_voc (voc_id)
) DEFAULT CHARSET = utf8mb4;
