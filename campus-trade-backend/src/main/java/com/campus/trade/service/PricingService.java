package com.campus.trade.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.entity.Category;
import com.campus.trade.entity.Goods;
import com.campus.trade.entity.PriceSuggestion;
import com.campus.trade.mapper.CategoryMapper;
import com.campus.trade.mapper.GoodsMapper;
import com.campus.trade.mapper.PriceSuggestionMapper;
import com.fasterxml.jackson.databind.JsonNode;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.*;

/**
 * 定价助手服务（双通道实现）
 *
 * 通道1（保底）：price_suggestion 表 —— ML 离线批量打分的结果，直接查表。
 * 通道2（在线）：FastAPI /predict/price —— 发布页实时交互式预测。
 *
 * 降级链：在线推理失败 -> 查表 -> 规则法（品类均值×折旧），任一环节可用即可。
 */
@Service
public class PricingService {

    private static final Logger log = LoggerFactory.getLogger(PricingService.class);

    @Autowired
    private PriceSuggestionMapper priceSuggestionMapper;
    @Autowired
    private GoodsMapper goodsMapper;
    @Autowired
    private CategoryMapper categoryMapper;
    @Autowired
    private AiClientService aiClient;

    /** 品类折旧系数（规则法降级用），与 ML 训练数据的品类保值率一致 */
    private static final Map<Long, Double> CATEGORY_RETAIN = Map.of(
            1L, 0.74,   // 书籍教材
            2L, 0.64,   // 电子产品
            3L, 0.68,   // 生活用品
            4L, 0.70,   // 运动器材
            5L, 0.56,   // 衣物鞋帽
            6L, 0.61    // 其他
    );

    /**
     * 商品定价建议（用于已发布商品的详情页/我的商品页）。
     * 优先读取离线结果表。
     */
    public Map<String, Object> suggestionForGoods(Long goodsId) {
        LambdaQueryWrapper<PriceSuggestion> q = new LambdaQueryWrapper<>();
        q.eq(PriceSuggestion::getGoodsId, goodsId);
        PriceSuggestion ps = priceSuggestionMapper.selectOne(q);

        Map<String, Object> out = new LinkedHashMap<>();
        if (ps != null) {
            out.put("p10", ps.getP10());
            out.put("p25", ps.getP25());
            out.put("p50", ps.getP50());
            out.put("p75", ps.getP75());
            out.put("p90", ps.getP90());
            out.put("modelVersion", ps.getModelVersion());
            out.put("degraded", false);
            out.put("source", "离线模型");
            // 与当前定价对比，生成诊断
            Goods g = goodsMapper.selectById(goodsId);
            if (g != null && ps.getP50() != null && ps.getP50().doubleValue() > 0) {
                out.putAll(diagnose(g.getPrice(), ps.getP50()));
            }
            // 解析 SHAP 解释
            try {
                com.fasterxml.jackson.databind.ObjectMapper m = new com.fasterxml.jackson.databind.ObjectMapper();
                out.put("factors", m.readTree(ps.getReasonJson() == null ? "[]" : ps.getReasonJson()));
            } catch (Exception e) {
                out.put("factors", Collections.emptyList());
            }
            return out;
        }

        // ---- 降级：规则法 ----
        Goods g = goodsMapper.selectById(goodsId);
        if (g == null) {
            return Collections.emptyMap();
        }
        return ruleBased(g.getCategoryId(), g.getOriginalPrice(), 3, out);
    }

    /**
     * 发布页实时定价预测（用户填表时即时调用）。
     * 优先走在线推理（响应快、可交互），失败则用规则法。
     */
    public Map<String, Object> predictForPublish(Map<String, Object> req) {
        Long categoryId = asLong(req.get("categoryId"), 6L);
        Double originalPrice = asDouble(req.get("originalPrice"), 0.0);
        Integer useMonths = asInt(req.get("useMonths"), 0);
        Integer conditionRank = asInt(req.get("conditionRank"), 2);
        Integer hasAccessory = asInt(req.get("hasAccessory"), 0);
        String title = String.valueOf(req.getOrDefault("title", ""));
        String description = String.valueOf(req.getOrDefault("description", ""));

        // ---- 通道2：在线推理 ----
        // 注意：必须把 textLen/description/itemTag 一并传入，否则在线特征与训练
        // 特征不一致（训练-服务偏斜）。实测缺失 description 会造成 2~5% 预测偏移，
        // 缺失 itemTag 会造成 one-hot 特征偏斜。itemTag 由标题推导。
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("category_id", categoryId);
        body.put("original_price", Math.max(originalPrice, 0.01));
        body.put("use_months", useMonths);
        body.put("condition_rank", conditionRank);
        body.put("has_accessory", hasAccessory);
        body.put("brand_known", asInt(req.get("brandKnown"), 0));
        body.put("image_count", asInt(req.get("imageCount"), 2));
        body.put("seller_credit", asInt(req.get("sellerCredit"), 100));
        body.put("publish_month", java.time.LocalDate.now().getMonthValue());
        body.put("title", title);
        body.put("description", description);
        // item_tag：调用方未提供时由 Python 侧从标题推导，这里直接透传
        Object itemTag = req.get("itemTag");
        if (itemTag != null && !String.valueOf(itemTag).isBlank()) {
            body.put("item_tag", String.valueOf(itemTag));
        }

        JsonNode node = aiClient.post("/predict/price", body);
        if (node != null && node.has("p50")) {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("p10", node.path("p10").asDouble());
            out.put("p25", node.path("p25").asDouble());
            out.put("p50", node.path("p50").asDouble());
            out.put("p75", node.path("p75").asDouble());
            out.put("p90", node.path("p90").asDouble());
            out.put("latencyMs", node.path("latency_ms").asDouble());
            out.put("degraded", false);
            out.put("source", "AI实时推理");

            // 价格决策层：收益优先价 / 快速出手价 / 30 天成交概率
            JsonNode decision = node.get("decision");
            if (decision != null && decision.isObject()) {
                out.put("decision", decision);
            }

            // 取解释
            JsonNode ex = aiClient.post("/predict/price/explain", body);
            if (ex != null && ex.has("factors")) {
                out.put("factors", ex.get("factors"));
            }
            return out;
        }

        // ---- 降级：规则法 ----
        log.debug("在线定价推理不可用，降级到规则法");
        Map<String, Object> out = new LinkedHashMap<>();
        out = ruleBased(categoryId, BigDecimal.valueOf(originalPrice), conditionRank, out);
        out.put("source", "规则法降级");
        out.put("degraded", true);
        return out;
    }

    /**
     * 规则法定价（最终降级方案）。
     * 与 ML 模型使用同样的业务逻辑：品类保值率 × 使用时长折旧 × 成色系数。
     */
    private Map<String, Object> ruleBased(Long categoryId, BigDecimal originalPrice,
                                          int conditionRank, Map<String, Object> out) {
        double base = originalPrice == null ? 0.0 : originalPrice.doubleValue();
        double retain = CATEGORY_RETAIN.getOrDefault(categoryId, 0.62);
        double condFactor = switch (Math.max(0, Math.min(conditionRank, 5))) {
            case 0 -> 1.28;
            case 1 -> 1.15;
            case 2 -> 1.00;
            case 3 -> 0.86;
            case 4 -> 0.72;
            default -> 0.55;
        };
        double p50 = base * retain * condFactor;
        p50 = Math.max(p50, 1.0);

        out.put("p50", round2(p50));
        out.put("p25", round2(p50 * 0.80));
        out.put("p10", round2(p50 * 0.62));
        out.put("p75", round2(p50 * 1.22));
        out.put("p90", round2(p50 * 1.50));
        out.put("degraded", true);
        out.put("source", "规则法");
        return out;
    }

    /** 定价合理性诊断 */
    private Map<String, Object> diagnose(BigDecimal current, BigDecimal suggested) {
        Map<String, Object> m = new LinkedHashMap<>();
        if (current == null || suggested == null || suggested.doubleValue() <= 0) {
            m.put("diagnosis", "无法评估");
            return m;
        }
        double dev = (current.doubleValue() - suggested.doubleValue()) / suggested.doubleValue() * 100;
        m.put("deviationPct", round2(dev));
        String diag;
        if (dev > 30) diag = String.format("定价偏高 %.0f%%，可能滞销", dev);
        else if (dev > 10) diag = String.format("略高于建议价 %.0f%%", dev);
        else if (dev < -30) diag = String.format("定价偏低 %.0f%%，可能吃亏", Math.abs(dev));
        else if (dev < -10) diag = String.format("略低于建议价 %.0f%%", Math.abs(dev));
        else diag = "价格合理";
        m.put("diagnosis", diag);
        m.put("reasonable", Math.abs(dev) <= 10);
        return m;
    }

    private static double round2(double v) {
        return BigDecimal.valueOf(v).setScale(2, RoundingMode.HALF_UP).doubleValue();
    }

    private static Long asLong(Object o, Long def) {
        if (o == null) return def;
        try { return Long.valueOf(String.valueOf(o).trim()); } catch (Exception e) { return def; }
    }

    private static Double asDouble(Object o, Double def) {
        if (o == null) return def;
        try { return Double.valueOf(String.valueOf(o).trim()); } catch (Exception e) { return def; }
    }

    private static Integer asInt(Object o, Integer def) {
        if (o == null) return def;
        try { return (int) Double.parseDouble(String.valueOf(o).trim()); } catch (Exception e) { return def; }
    }
}
