package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.service.FavoriteService;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/api/favorite")
public class FavoriteController {

    @Autowired
    private FavoriteService favoriteService;

    @PostMapping
    public Result<?> add(@RequestBody Map<String, Long> body, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        favoriteService.add(userId, body.get("goodsId"));
        return Result.success();
    }

    @DeleteMapping("/{goodsId}")
    public Result<?> remove(@PathVariable Long goodsId, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        favoriteService.remove(userId, goodsId);
        return Result.success();
    }

    @GetMapping
    public Result<?> list(HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(favoriteService.listByUser(userId));
    }

    @GetMapping("/check/{goodsId}")
    public Result<?> check(@PathVariable Long goodsId, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(favoriteService.isFavorited(userId, goodsId));
    }
}
