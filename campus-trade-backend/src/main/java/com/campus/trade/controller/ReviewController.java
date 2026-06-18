package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.dto.ReviewDTO;
import com.campus.trade.service.ReviewService;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/review")
public class ReviewController {

    @Autowired
    private ReviewService reviewService;

    @PostMapping
    public Result<?> create(@Valid @RequestBody ReviewDTO dto, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        reviewService.create(userId, dto);
        return Result.success();
    }

    @GetMapping("/goods/{goodsId}")
    public Result<?> getByGoods(@PathVariable Long goodsId) {
        return Result.success(reviewService.getByGoodsId(goodsId));
    }

    @GetMapping("/user/{userId}")
    public Result<?> getByUser(@PathVariable Long userId) {
        return Result.success(reviewService.getByUserId(userId));
    }
}
