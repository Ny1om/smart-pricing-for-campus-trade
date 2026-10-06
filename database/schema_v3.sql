-- =====================================================================
-- 校园二手智能定价与推荐系统 v3.0 — 增量建表脚本
-- 说明：追加式设计，不修改任何已有表与字段，与 v2.0 schema 完全兼容。
-- 执行：mysql -u root -p --default-character-set=utf8mb4 campus_trade < schema_v3.sql
-- =====================================================================

-- ---------------------------------------------------------------------
-- 1. 用户行为埋点表
--    推荐系统的监督信号来源。记录曝光/点击/收藏/下单四类事件。
--    关键设计：记录 position（曝光位置）与 model_version，
--    前者用于位置偏差校正（IPS/DR），后者用于模型效果归因。
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS user_behavior (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id BIGINT NOT NULL COMMENT '用户ID',
    goods_id BIGINT NOT NULL COMMENT '商品ID',
    event VARCHAR(20) NOT NULL COMMENT '事件类型: EXPOSE/CLICK/FAVORITE/ORDER',
    position INT DEFAULT 0 COMMENT '该商品在列表中的位置(从0开始)，用于位置偏差校正',
    scene VARCHAR(20) DEFAULT 'HOME' COMMENT '场景: HOME/SEARCH/DETAIL/SIMILAR',
    model_version VARCHAR(50) DEFAULT '' COMMENT '产生该次曝光的模型版本，用于归因',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_user_time (user_id, created_at),
    INDEX idx_goods_time (goods_id, created_at),
    INDEX idx_event_time (event, created_at),
    INDEX idx_scene (scene)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '用户行为埋点表';

-- ---------------------------------------------------------------------
-- 2. 商品定价建议表（离线批打分结果）
--    定价模型的离线输出。后端优先读此表（零跨语言延迟、服务挂了也能用）。
--    reason_json 存放 SHAP 解释，供前端"为什么是这个价"展示。
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS price_suggestion (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    goods_id BIGINT NOT NULL UNIQUE COMMENT '商品ID',
    p10 DECIMAL(10,2) COMMENT '建议价 P10 下界',
    p25 DECIMAL(10,2) COMMENT '建议价 P25',
    p50 DECIMAL(10,2) COMMENT '建议价中位数(主推荐值)',
    p75 DECIMAL(10,2) COMMENT '建议价 P75',
    p90 DECIMAL(10,2) COMMENT '建议价 P90 上界',
    reason_json JSON COMMENT 'SHAP 解释: top特征贡献列表',
    model_version VARCHAR(50) DEFAULT '' COMMENT '模型版本',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_model_version (model_version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '商品定价建议表';

-- ---------------------------------------------------------------------
-- 3. 离线推荐结果表
--    召回+排序后的 TopN 结果预写入此表，后端直接查表返回。
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rec_result (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id BIGINT NOT NULL COMMENT '用户ID',
    scene VARCHAR(20) NOT NULL DEFAULT 'HOME' COMMENT '场景: HOME/SIMILAR',
    goods_id BIGINT NOT NULL COMMENT '推荐商品ID',
    rank_no INT NOT NULL COMMENT '排名，从1开始',
    score DOUBLE COMMENT '排序分数',
    recall_source VARCHAR(50) DEFAULT '' COMMENT '召回来源: HOT/ITEMCF/BPR/CONTENT',
    model_version VARCHAR(50) DEFAULT '' COMMENT '模型版本',
    expire_at DATETIME COMMENT '过期时间，过期则重新计算',
    UNIQUE KEY uk_user_scene_goods (user_id, scene, goods_id),
    INDEX idx_user_scene_rank (user_id, scene, rank_no)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '离线推荐结果表';

-- ---------------------------------------------------------------------
-- 4. 模型版本注册表
--    记录每次训练产出的模型及其评估指标，支持版本回滚与实验对比。
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_version (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(50) NOT NULL COMMENT '模型名: pricing/recall_itemcf/ranker_lgbm/ncf/deepfm',
    version VARCHAR(50) NOT NULL COMMENT '版本号',
    path VARCHAR(255) COMMENT '模型文件路径',
    metrics_json JSON COMMENT '评估指标: {mae, rmse, ndcg10, ...}',
    is_active TINYINT(1) DEFAULT 0 COMMENT '是否为当前线上版本',
    trained_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uk_name_version (name, version),
    INDEX idx_active (name, is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '模型版本表';

-- ---------------------------------------------------------------------
-- 5. 商品增强特征表
--    文本理解模块（模块C）的产出，供定价与推荐共用，避免在线重复计算。
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS goods_feature (
    goods_id BIGINT PRIMARY KEY COMMENT '商品ID',
    condition_level VARCHAR(20) COMMENT '成色: 全新/几乎全新/九成新/八成新/七成新及以下',
    brand VARCHAR(50) COMMENT '品牌',
    use_months INT COMMENT '已使用时长(月)',
    has_accessory TINYINT(1) DEFAULT 0 COMMENT '配件是否完整',
    keywords VARCHAR(255) COMMENT '抽取的关键词(逗号分隔)',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT '商品增强特征表';
