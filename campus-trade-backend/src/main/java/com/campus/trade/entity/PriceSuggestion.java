package com.campus.trade.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.math.BigDecimal;
import java.time.LocalDateTime;

/**
 * 商品定价建议（由机器学习模型离线生成）
 * 对应表 price_suggestion
 */
@Data
@TableName("price_suggestion")
public class PriceSuggestion {
    @TableId(type = IdType.AUTO)
    private Long id;
    private Long goodsId;
    /** 建议价分位数：p10 ~ p90，p50 为主推荐值 */
    private BigDecimal p10;
    private BigDecimal p25;
    private BigDecimal p50;
    private BigDecimal p75;
    private BigDecimal p90;
    /** SHAP 解释（JSON 字符串） */
    private String reasonJson;
    private String modelVersion;
    private LocalDateTime updatedAt;
}
