package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.service.AiClientService;
import com.campus.trade.service.PricingService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

/**
 * AI 智能定价接口
 *
 * 对应产品功能 A1（发布页定价助手）、A2（定价合理性诊断）、A3（价格解释）。
 */
@RestController
@RequestMapping("/api/ai")
public class AiController {

    @Autowired
    private PricingService pricingService;
    @Autowired
    private AiClientService aiClient;

    /**
     * 发布页实时定价预测。
     * 前端在用户填写表单时（防抖后）调用，返回建议价格区间与解释。
     */
    @PostMapping("/price-suggest")
    public Result<?> priceSuggest(@RequestBody Map<String, Object> req) {
        return Result.success(pricingService.predictForPublish(req));
    }

    /**
     * 获取指定商品的定价建议（含诊断与解释）。
     */
    @GetMapping("/price-suggest/{goodsId}")
    public Result<?> priceSuggestForGoods(@PathVariable Long goodsId) {
        return Result.success(pricingService.suggestionForGoods(goodsId));
    }

    /**
     * AI 服务状态（用于监控与演示降级能力）。
     */
    @GetMapping("/status")
    public Result<?> status() {
        return Result.success(aiClient.status());
    }
}
