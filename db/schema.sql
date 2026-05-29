-- Database schema for the Taobao dataset used by FRec sequential recommendation models.
--
-- Tables and columns are derived from the data pipelines defined in
--   configs/taobao_caser.yaml
--   configs/taobao_clsr.yaml
--   configs/taobao_comi.yaml
--   configs/taobao_dfn.yaml
-- and from the SequentialIterator (recommenders/models/deeprec/io/sequential_iterator.py).

-- ---------------------------------------------------------------------------
-- Vocabulary / dimension tables
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS users (
    user_id   INTEGER PRIMARY KEY,
    user_hash TEXT    NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS items (
    item_id   INTEGER PRIMARY KEY,
    item_hash TEXT    NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS categories (
    category_id   INTEGER PRIMARY KEY,
    category_hash TEXT    NOT NULL UNIQUE
);

-- ---------------------------------------------------------------------------
-- Interaction table  (one row per labelled event)
--
-- Columns map to the tab-separated fields parsed by
-- SequentialIterator.parser_one_line:
--   label | user_hash | item_hash | item_cate | operation_time | ...
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    label          INTEGER NOT NULL,           -- 0 / 1
    user_id        INTEGER NOT NULL,
    item_id        INTEGER NOT NULL,
    category_id    INTEGER NOT NULL,
    operation_time REAL    NOT NULL,            -- unix timestamp
    FOREIGN KEY (user_id)     REFERENCES users(user_id),
    FOREIGN KEY (item_id)     REFERENCES items(item_id),
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);

-- ---------------------------------------------------------------------------
-- User-item interaction history  (denormalised sequence entries)
--
-- Each row represents one historical item in a user's sequence.
-- position = 0 is the oldest item in that sequence.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS user_item_history (
    history_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL,
    item_id     INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    timestamp   REAL    NOT NULL,               -- unix timestamp of the action
    position    INTEGER NOT NULL,               -- ordinal position in sequence
    FOREIGN KEY (user_id)     REFERENCES users(user_id),
    FOREIGN KEY (item_id)     REFERENCES items(item_id),
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);

-- ---------------------------------------------------------------------------
-- Fatigue features table  (model-specific: DFN / FRec)
--
-- Pre-computed fatigue signals used by the DFN model
-- (configs/taobao_dfn.yaml) via gen_fatigue_features().
-- Columns correspond to counts within three time windows
-- (1 h, 3 h, 24 h) as defined in deeprec_utils.gen_fatigue_features.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fatigue_features (
    feature_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER NOT NULL,
    item_id             INTEGER NOT NULL,
    target_category_id  INTEGER NOT NULL,
    cnt_1h              INTEGER NOT NULL DEFAULT 0,  -- #items within 1 hour
    cnt_target_1h       INTEGER NOT NULL DEFAULT 0,  -- #target-category items within 1 hour
    cnt_3h              INTEGER NOT NULL DEFAULT 0,  -- #items within 3 hours
    cnt_target_3h       INTEGER NOT NULL DEFAULT 0,  -- #target-category items within 3 hours
    cnt_24h             INTEGER NOT NULL DEFAULT 0,  -- #items within 24 hours
    cnt_target_24h      INTEGER NOT NULL DEFAULT 0,  -- #target-category items within 24 hours
    FOREIGN KEY (user_id)            REFERENCES users(user_id),
    FOREIGN KEY (item_id)            REFERENCES items(item_id),
    FOREIGN KEY (target_category_id) REFERENCES categories(category_id)
);

-- ===================================================================
-- INDEXES
-- ===================================================================
--
-- Each index below is justified by a query pattern found in the
-- data-loading / feature-engineering code for the four Taobao configs.

-- ------- Vocabulary lookups (WHERE) ----------------------------------
-- SequentialIterator.parser_one_line looks up user_hash, item_hash,
-- and category_hash in their respective dictionaries.
-- The UNIQUE constraint on *_hash already creates an implicit index,
-- but we add explicit ones for clarity and to support covering queries.

CREATE INDEX IF NOT EXISTS idx_users_hash
    ON users (user_hash);

CREATE INDEX IF NOT EXISTS idx_items_hash
    ON items (item_hash);

CREATE INDEX IF NOT EXISTS idx_categories_hash
    ON categories (category_hash);

-- ------- interactions table ------------------------------------------

-- WHERE label = ?
-- Used when splitting positive / negative instances during batch
-- construction (neg_idx filtering in _convert_data).
CREATE INDEX IF NOT EXISTS idx_interactions_label
    ON interactions (label);

-- WHERE user_id = ?   (also serves JOINs with users table)
-- Every model config looks up interactions per user.
CREATE INDEX IF NOT EXISTS idx_interactions_user_id
    ON interactions (user_id);

-- WHERE item_id = ?   (also serves JOINs with items table)
-- Negative sampling randomly picks items; item-level lookups are frequent.
CREATE INDEX IF NOT EXISTS idx_interactions_item_id
    ON interactions (item_id);

-- WHERE category_id = ?
-- DFN fatigue features count items by target category; CLSR and ComiRec
-- also filter by category during contrastive / multi-interest extraction.
CREATE INDEX IF NOT EXISTS idx_interactions_category_id
    ON interactions (category_id);

-- ORDER BY operation_time
-- Sequences are inherently time-ordered; sorting by timestamp is the
-- primary ordering dimension.
CREATE INDEX IF NOT EXISTS idx_interactions_time
    ON interactions (operation_time);

-- Composite: WHERE user_id = ? ORDER BY operation_time
-- Building per-user sequences sorted chronologically is the core
-- operation for all four model configs (Caser, CLSR, ComiRec, DFN).
CREATE INDEX IF NOT EXISTS idx_interactions_user_time
    ON interactions (user_id, operation_time);

-- Composite: WHERE user_id = ? AND item_id = ?
-- Used when computing fatigue by checking how often a user interacted
-- with the same item (FRec contrastive learning, DFN fatigue).
CREATE INDEX IF NOT EXISTS idx_interactions_user_item
    ON interactions (user_id, item_id);

-- Composite: WHERE user_id = ? AND category_id = ? AND operation_time >= ?
-- DFN model's gen_fatigue_features filters the user's history by
-- target category within time windows (1 h / 3 h / 24 h).
CREATE INDEX IF NOT EXISTS idx_interactions_user_cat_time
    ON interactions (user_id, category_id, operation_time);

-- ------- user_item_history table ------------------------------------

-- WHERE user_id = ? ORDER BY position
-- Retrieving a user's full ordered history sequence is the fundamental
-- operation for every sequential model.
CREATE INDEX IF NOT EXISTS idx_history_user_position
    ON user_item_history (user_id, position);

-- WHERE user_id = ? ORDER BY timestamp
-- Temporal ordering of history items for time-aware models (CLSR uses
-- time4lstm; Caser uses recent-L items; DFN uses time_to_now filtering).
CREATE INDEX IF NOT EXISTS idx_history_user_timestamp
    ON user_item_history (user_id, timestamp);

-- WHERE user_id = ? AND category_id = ?
-- DFN fatigue: counts history items matching the target category.
-- CLSR contrastive learning: filters by category in recent history.
CREATE INDEX IF NOT EXISTS idx_history_user_category
    ON user_item_history (user_id, category_id);

-- WHERE user_id = ? AND item_id = ?
-- FRec fatigue-aware contrastive learning replaces items in the
-- recent window when the target item's frequency is below 50 %.
CREATE INDEX IF NOT EXISTS idx_history_user_item
    ON user_item_history (user_id, item_id);

-- Composite: WHERE user_id = ? AND category_id = ? AND timestamp >= ?
-- DFN model: counting items of the target category within time windows.
-- This three-column index covers the most selective fatigue query path.
CREATE INDEX IF NOT EXISTS idx_history_user_cat_time
    ON user_item_history (user_id, category_id, timestamp);

-- ------- fatigue_features table -------------------------------------

-- WHERE user_id = ? AND target_category_id = ?
-- Looking up pre-computed fatigue signals for a user × category pair.
CREATE INDEX IF NOT EXISTS idx_fatigue_user_category
    ON fatigue_features (user_id, target_category_id);

-- WHERE user_id = ? AND item_id = ?
-- Looking up fatigue signals for a specific user × item interaction.
CREATE INDEX IF NOT EXISTS idx_fatigue_user_item
    ON fatigue_features (user_id, item_id);
