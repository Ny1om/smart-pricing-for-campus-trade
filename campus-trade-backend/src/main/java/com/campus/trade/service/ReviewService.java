package com.campus.trade.service;

import com.campus.trade.dto.ReviewDTO;
import com.campus.trade.entity.Review;

import java.util.List;
import java.util.Map;

public interface ReviewService {
    void create(Long reviewerId, ReviewDTO dto);
    List<Map<String, Object>> getByGoodsId(Long goodsId);
    List<Map<String, Object>> getByUserId(Long userId);
}
