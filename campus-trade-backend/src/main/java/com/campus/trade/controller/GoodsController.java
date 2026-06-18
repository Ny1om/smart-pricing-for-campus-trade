package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.dto.GoodsPublishDTO;
import com.campus.trade.dto.GoodsSearchDTO;
import com.campus.trade.service.FileService;
import com.campus.trade.service.GoodsService;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.ArrayList;
import java.util.List;

@RestController
@RequestMapping("/api/goods")
public class GoodsController {

    @Autowired
    private GoodsService goodsService;
    @Autowired
    private FileService fileService;

    @PostMapping// 发布商品
    public Result<?> publish(@Valid @RequestBody GoodsPublishDTO dto, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        goodsService.publish(userId, dto);
        return Result.success();
    }

    @PutMapping("/{id}")// 更新商品
    public Result<?> update(@PathVariable Long id, @Valid @RequestBody GoodsPublishDTO dto, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        goodsService.update(userId, id, dto);
        return Result.success();
    }

    @DeleteMapping("/{id}")// 删除商品
    public Result<?> delete(@PathVariable Long id, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        goodsService.delete(userId, id);
        return Result.success();
    }

    @GetMapping("/{id}")// 获取商品详情
    public Result<?> detail(@PathVariable Long id) {
        return Result.success(goodsService.getDetail(id));
    }

    @PostMapping("/search")// 搜索商品
    public Result<?> search(@RequestBody GoodsSearchDTO dto) {
        return Result.success(goodsService.search(dto));
    }

    @GetMapping("/my")// 获取我的商品列表
    public Result<?> myGoods(@RequestParam(defaultValue = "1") int page,
                              @RequestParam(defaultValue = "12") int size,
                              HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(goodsService.getMyGoods(userId, page, size));
    }

    @PostMapping("/upload-images")// 上传商品图片
    public Result<?> uploadImages(@RequestParam("files") List<MultipartFile> files) {
        List<String> urls = new ArrayList<>();
        for (MultipartFile file : files) {
            urls.add(fileService.upload(file));
        }
        return Result.success(urls);
    }
}
