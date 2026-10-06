package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.entity.UserBehavior;
import com.campus.trade.mapper.UserBehaviorMapper;
import jakarta.servlet.http.HttpServletRequest;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 用户行为埋点接口
 *
 * 前端 track.js 上报曝光/点击/收藏/下单事件，是推荐系统的监督信号来源。
 *
 * 关键字段说明：
 *  - position：商品在列表中的位置，用于位置偏差校正（IPS/DR）
 *  - scene：HOME/SEARCH/DETAIL/SIMILAR
 *  - modelVersion：产生该次曝光的模型版本，用于效果归因
 *
 * 性能考虑：埋点上报必须轻量，采用批量写入 + 异常吞掉策略，
 * 埋点失败绝不能影响主业务流程。
 */
@RestController
@RequestMapping("/api/behavior")
public class BehaviorController {

    private static final Logger log = LoggerFactory.getLogger(BehaviorController.class);

    @Autowired
    private UserBehaviorMapper userBehaviorMapper;

    /**
     * 批量上报行为事件。
     * 请求体：{ "events": [ {"goodsId":1,"event":"CLICK","position":0,"scene":"HOME"} ] }
     */
    @PostMapping("/report")
    public Result<?> report(@RequestBody Map<String, Object> body, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        if (userId == null) {
            // 未登录用户的行为也可记录（用于冷启动分析），此处简化处理为忽略
            return Result.success();
        }

        Object raw = body.get("events");
        if (!(raw instanceof List<?> list) || list.isEmpty()) {
            return Result.success();
        }

        try {
            List<UserBehavior> rows = new ArrayList<>();
            Object mv = body.get("modelVersion");
            String modelVersion = mv == null ? "" : String.valueOf(mv);
            for (Object o : list) {
                if (!(o instanceof Map<?, ?> m)) continue;
                UserBehavior b = new UserBehavior();
                b.setUserId(userId);
                b.setGoodsId(asLong(m.get("goodsId")));
                b.setEvent(normalizeEvent(m.get("event")));
                b.setPosition(asInt(m.get("position"), 0));
                Object sceneVal = m.get("scene");
                b.setScene(sceneVal == null ? "HOME" : String.valueOf(sceneVal));
                b.setModelVersion(modelVersion);
                if (b.getGoodsId() != null && b.getEvent() != null) {
                    rows.add(b);
                }
                if (rows.size() >= 200) break;   // 单次上报上限，防滥用
            }
            for (UserBehavior b : rows) {
                userBehaviorMapper.insert(b);
            }
        } catch (Exception e) {
            // 埋点失败不影响主流程
            log.warn("行为埋点写入失败: {}", e.getMessage());
        }
        return Result.success();
    }

    private static String normalizeEvent(Object o) {
        if (o == null) return null;
        String s = String.valueOf(o).toUpperCase();
        return switch (s) {
            case "EXPOSE", "CLICK", "FAVORITE", "ORDER" -> s;
            default -> null;
        };
    }

    private static Long asLong(Object o) {
        if (o == null) return null;
        try { return Long.valueOf(String.valueOf(o).trim()); } catch (Exception e) { return null; }
    }

    private static Integer asInt(Object o, Integer def) {
        if (o == null) return def;
        try { return (int) Double.parseDouble(String.valueOf(o).trim()); } catch (Exception e) { return def; }
    }
}
