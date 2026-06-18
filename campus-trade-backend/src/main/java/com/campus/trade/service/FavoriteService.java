package com.campus.trade.service;

import java.util.List;
import java.util.Map;

public interface FavoriteService {
    void add(Long userId, Long goodsId);
    void remove(Long userId, Long goodsId);
    List<Map<String, Object>> listByUser(Long userId);// 返回用户收藏的商品列表，每个商品包含基本信息和收藏时间
    boolean isFavorited(Long userId, Long goodsId);// 判断用户是否收藏了某个商品
}
