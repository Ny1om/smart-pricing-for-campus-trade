package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.common.BusinessException;
import com.campus.trade.dto.ReviewDTO;
import com.campus.trade.entity.Order;
import com.campus.trade.entity.Review;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.OrderMapper;
import com.campus.trade.mapper.ReviewMapper;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.ReviewService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import org.springframework.transaction.annotation.Transactional;

import java.util.*;
import java.util.stream.Collectors;

@Service
public class ReviewServiceImpl implements ReviewService {

    @Autowired
    private ReviewMapper reviewMapper;
    @Autowired
    private OrderMapper orderMapper;
    @Autowired
    private UserMapper userMapper;

    @Override
    @Transactional
    public void create(Long reviewerId, ReviewDTO dto) {
        Order order = orderMapper.selectById(dto.getOrderId());
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!"COMPLETED".equals(order.getStatus())) throw new BusinessException(400, "订单未完成，无法评价");
        if (!order.getBuyerId().equals(reviewerId) && !order.getSellerId().equals(reviewerId)) {
            throw new BusinessException(403, "无权评价");
        }
        Review exist = reviewMapper.selectOne(new LambdaQueryWrapper<Review>()
                .eq(Review::getOrderId, dto.getOrderId()));
        if (exist != null) throw new BusinessException(400, "已评价过该订单");

        Long targetUserId = order.getBuyerId().equals(reviewerId) ? order.getSellerId() : order.getBuyerId();

        Review review = new Review();
        review.setOrderId(dto.getOrderId());
        review.setGoodsId(order.getGoodsId());
        review.setReviewerId(reviewerId);
        review.setTargetUserId(targetUserId);
        review.setRating(dto.getRating());
        review.setContent(dto.getContent() != null ? dto.getContent() : "");
        reviewMapper.insert(review);

        updateCreditScore(targetUserId);
    }

    @Override
    public List<Map<String, Object>> getByGoodsId(Long goodsId) {
        LambdaQueryWrapper<Review> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Review::getGoodsId, goodsId).orderByDesc(Review::getCreatedAt);
        return buildReviewVOs(reviewMapper.selectList(wrapper));
    }

    @Override
    public List<Map<String, Object>> getByUserId(Long userId) {
        LambdaQueryWrapper<Review> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Review::getTargetUserId, userId).orderByDesc(Review::getCreatedAt);
        return buildReviewVOs(reviewMapper.selectList(wrapper));
    }

    private void updateCreditScore(Long userId) {
        LambdaQueryWrapper<Review> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Review::getTargetUserId, userId);
        List<Review> reviews = reviewMapper.selectList(wrapper);
        double avg = reviews.stream().mapToInt(Review::getRating).average().orElse(5.0);
        int score = (int) (avg * 20);
        User user = new User();
        user.setId(userId);
        user.setCreditScore(score);
        userMapper.updateById(user);
    }

    private List<Map<String, Object>> buildReviewVOs(List<Review> reviews) {
        if (reviews.isEmpty()) return Collections.emptyList();
        List<Long> reviewerIds = reviews.stream().map(Review::getReviewerId).distinct().collect(Collectors.toList());
        Map<Long, User> userMap = userMapper.selectBatchIds(reviewerIds).stream()
                .collect(Collectors.toMap(User::getId, u -> u));

        List<Map<String, Object>> result = new ArrayList<>();
        for (Review r : reviews) {
            User reviewer = userMap.get(r.getReviewerId());
            Map<String, Object> map = new HashMap<>();
            map.put("id", r.getId());
            map.put("rating", r.getRating());
            map.put("content", r.getContent());
            map.put("createdAt", r.getCreatedAt());
            map.put("reviewerName", reviewer != null ? reviewer.getUsername() : "");
            map.put("reviewerAvatar", reviewer != null ? reviewer.getAvatar() : "");
            result.add(map);
        }
        return result;
    }
}
