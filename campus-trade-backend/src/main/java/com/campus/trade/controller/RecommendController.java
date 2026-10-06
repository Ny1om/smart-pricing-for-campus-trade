package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.service.RecommendService;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

/**
 * 推荐接口
 *
 * 对应产品功能 B1（猜你喜欢）、B2（相似商品）。
 */
@RestController
@RequestMapping("/api/recommend")
public class RecommendController {

    @Autowired
    private RecommendService recommendService;

    /**
     * 首页「猜你喜欢」。
     * 登录用户获得个性化推荐；未登录则返回热门商品（冷启动策略）。
     */
    @GetMapping("/home")
    public Result<?> home(@RequestParam(defaultValue = "12") int limit,
                          HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(recommendService.recommendHome(userId, limit));
    }

    /**
     * 相似商品推荐（商品详情页）。
     * 该接口为公开接口，无需登录。
     */
    @GetMapping("/similar/{goodsId}")
    public Result<?> similar(@PathVariable Long goodsId,
                             @RequestParam(defaultValue = "8") int limit) {
        return Result.success(recommendService.recommendSimilar(goodsId, limit));
    }
}
