package com.campus.trade.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.entity.Goods;
import com.campus.trade.entity.RecResult;
import com.campus.trade.mapper.GoodsMapper;
import com.campus.trade.mapper.RecResultMapper;
import com.fasterxml.jackson.databind.JsonNode;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.*;

/**
 * 推荐服务（双通道实现）
 *
 * 通道1（保底）：读取 ML 离线写入的 rec_result 表 —— 零跨语言延迟，永不失败。
 * 通道2（在线）：调用 FastAPI /recommend/similar 做实时相似商品 —— 体现服务化能力。
 *
 * 前端拿到的是同一份数据结构，无需感知走了哪条通道。
 */
@Service
public class RecommendService {

    private static final Logger log = LoggerFactory.getLogger(RecommendService.class);

    @Autowired
    private RecResultMapper recResultMapper;
    @Autowired
    private GoodsMapper goodsMapper;
    @Autowired
    private AiClientService aiClient;

    /**
     * 首页「猜你喜欢」。
     *
     * 策略：优先用个性化推荐（rec_result），若该用户无数据（新用户冷启动），
     * 回退到热门商品。这对应产品需求中的「冷启动推荐」。
     */
    public List<Map<String, Object>> recommendHome(Long userId, int limit) {
        List<Map<String, Object>> out = new ArrayList<>();

        // ---- 通道1：个性化推荐（离线结果表）----
        if (userId != null) {
            LambdaQueryWrapper<RecResult> q = new LambdaQueryWrapper<>();
            q.eq(RecResult::getUserId, userId)
                    .eq(RecResult::getScene, "HOME")
                    .orderByAsc(RecResult::getRankNo)
                    .last("LIMIT " + Math.max(limit * 2, 20));
            List<RecResult> recs = recResultMapper.selectList(q);
            if (!recs.isEmpty()) {
                out = buildFromRecResults(recs, limit);
                if (!out.isEmpty()) {
                    return out;
                }
            }
        }

        // ---- 降级/冷启动：热门商品 ----
        log.debug("用户 {} 无个性化推荐数据，回退热门商品", userId);
        return hotGoods(limit);
    }

    /** 相似商品（详情页）。优先在线推理，失败则用同品类兜底。 */
    public List<Map<String, Object>> recommendSimilar(Long goodsId, int limit) {
        // ---- 通道2：在线推理 ----
        JsonNode node = aiClient.get("/recommend/similar/" + goodsId + "?top_k=" + limit);
        if (node != null && node.has("items")) {
            List<Map<String, Object>> out = new ArrayList<>();
            for (JsonNode it : node.get("items")) {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("id", it.path("goodsId").asLong());
                m.put("title", it.path("title").asText());
                m.put("price", it.path("price").asDouble());
                m.put("images", "");
                m.put("score", it.path("score").asDouble());
                m.put("source", "AI实时");
                out.add(m);
            }
            if (!out.isEmpty()) {
                return out;
            }
        }

        // ---- 降级：同品类商品 ----
        Goods target = goodsMapper.selectById(goodsId);
        if (target == null) {
            return Collections.emptyList();
        }
        LambdaQueryWrapper<Goods> q = new LambdaQueryWrapper<>();
        q.eq(Goods::getCategoryId, target.getCategoryId())
                .eq(Goods::getStatus, "ON_SALE")
                .ne(Goods::getId, goodsId)
                .orderByDesc(Goods::getViewCount)
                .last("LIMIT " + limit);
        List<Goods> list = goodsMapper.selectList(q);

        List<Map<String, Object>> out = new ArrayList<>();
        for (Goods g : list) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("id", g.getId());
            m.put("title", g.getTitle());
            m.put("price", g.getPrice());
            m.put("images", g.getImages());
            m.put("source", "同品类");
            out.add(m);
        }
        return out;
    }

    /** 把推荐结果表记录补全为商品信息 */
    private List<Map<String, Object>> buildFromRecResults(List<RecResult> recs, int limit) {
        List<Long> ids = new ArrayList<>();
        for (RecResult r : recs) {
            ids.add(r.getGoodsId());
            if (ids.size() >= limit * 2) break;
        }
        if (ids.isEmpty()) return Collections.emptyList();

        List<Goods> goods = goodsMapper.selectBatchIds(ids);
        Map<Long, Goods> map = new HashMap<>();
        for (Goods g : goods) {
            // 只推荐在售商品
            if ("ON_SALE".equals(g.getStatus())) {
                map.put(g.getId(), g);
            }
        }

        List<Map<String, Object>> out = new ArrayList<>();
        for (RecResult r : recs) {
            Goods g = map.get(r.getGoodsId());
            if (g == null) continue;   // 已售出/下架则跳过
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("id", g.getId());
            m.put("title", g.getTitle());
            m.put("price", g.getPrice());
            m.put("originalPrice", g.getOriginalPrice());
            m.put("images", g.getImages());
            m.put("categoryId", g.getCategoryId());
            m.put("viewCount", g.getViewCount());
            m.put("createdAt", g.getCreatedAt());
            m.put("score", r.getScore());
            m.put("recallSource", r.getRecallSource());
            m.put("source", "个性化推荐");
            out.add(m);
            if (out.size() >= limit) break;
        }
        return out;
    }

    /** 热门商品（降级基线） */
    private List<Map<String, Object>> hotGoods(int limit) {
        LambdaQueryWrapper<Goods> q = new LambdaQueryWrapper<>();
        q.eq(Goods::getStatus, "ON_SALE")
                .orderByDesc(Goods::getViewCount)
                .last("LIMIT " + limit);
        List<Goods> list = goodsMapper.selectList(q);
        List<Map<String, Object>> out = new ArrayList<>();
        for (Goods g : list) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("id", g.getId());
            m.put("title", g.getTitle());
            m.put("price", g.getPrice());
            m.put("images", g.getImages());
            m.put("viewCount", g.getViewCount());
            m.put("source", "热门推荐");
            out.add(m);
        }
        return out;
    }
}
