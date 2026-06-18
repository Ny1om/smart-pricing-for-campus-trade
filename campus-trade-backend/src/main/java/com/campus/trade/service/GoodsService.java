package com.campus.trade.service;

import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.campus.trade.dto.GoodsPublishDTO;
import com.campus.trade.dto.GoodsSearchDTO;
import com.campus.trade.entity.Goods;

import java.util.Map;

public interface GoodsService {
    void publish(Long sellerId, GoodsPublishDTO dto);
    void update(Long userId, Long goodsId, GoodsPublishDTO dto);
    void delete(Long userId, Long goodsId);
    Map<String, Object> getDetail(Long goodsId);
    Page<Map<String, Object>> search(GoodsSearchDTO dto);
    Page<Map<String, Object>> getMyGoods(Long sellerId, int page, int size);// 获取我的商品列表
}
