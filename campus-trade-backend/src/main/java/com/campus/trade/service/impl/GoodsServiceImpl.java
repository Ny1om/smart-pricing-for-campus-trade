package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.campus.trade.common.BusinessException;
import com.campus.trade.dto.GoodsPublishDTO;
import com.campus.trade.dto.GoodsSearchDTO;
import com.campus.trade.entity.Category;
import com.campus.trade.entity.Favorite;
import com.campus.trade.entity.Goods;
import com.campus.trade.entity.Order;
import com.campus.trade.entity.Review;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.CategoryMapper;
import com.campus.trade.mapper.FavoriteMapper;
import com.campus.trade.mapper.GoodsMapper;
import com.campus.trade.mapper.OrderMapper;
import com.campus.trade.mapper.ReviewMapper;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.GoodsService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.*;
import java.util.stream.Collectors;

@Service
public class GoodsServiceImpl implements GoodsService {
    
    @Autowired
    private GoodsMapper goodsMapper;
    @Autowired
    private UserMapper userMapper;
    @Autowired
    private CategoryMapper categoryMapper;
    @Autowired
    private FavoriteMapper favoriteMapper;
    @Autowired
    private ReviewMapper reviewMapper;
    @Autowired
    private OrderMapper orderMapper;

    @Override
    // 发布商品
    public void publish(Long sellerId, GoodsPublishDTO dto) {
        Goods goods = new Goods();
        goods.setTitle(dto.getTitle());
        goods.setDescription(dto.getDescription());
        goods.setPrice(dto.getPrice());
        goods.setOriginalPrice(dto.getOriginalPrice());
        goods.setCategoryId(dto.getCategoryId());
        goods.setSellerId(sellerId);
        goods.setImages(dto.getImages());
        goods.setStatus("ON_SALE");
        goods.setViewCount(0);
        goodsMapper.insert(goods);
    }

    @Override
    // 更新商品
    public void update(Long userId, Long goodsId, GoodsPublishDTO dto) {
        Goods goods = goodsMapper.selectById(goodsId);
        if (goods == null) throw new BusinessException(400, "商品不存在");
        if (!goods.getSellerId().equals(userId)) throw new BusinessException(403, "无权修改");
        goods.setTitle(dto.getTitle());
        goods.setDescription(dto.getDescription());
        goods.setPrice(dto.getPrice());
        goods.setOriginalPrice(dto.getOriginalPrice());
        goods.setCategoryId(dto.getCategoryId());
        if (dto.getImages() != null) goods.setImages(dto.getImages());
        goodsMapper.updateById(goods);
    }

    @Override
    @Transactional
    // 删除商品：首次删除为软删除（下架），已下架商品再次删除则彻底删除
    public void delete(Long userId, Long goodsId) {
        Goods goods = goodsMapper.selectById(goodsId);
        if (goods == null) throw new BusinessException(400, "商品不存在");
        if (!goods.getSellerId().equals(userId)) throw new BusinessException(403, "无权删除");

        if ("OFF_SHELF".equals(goods.getStatus())) {
            // 已下架商品，执行物理删除：先清理关联数据，再删除商品
            hardDelete(goodsId);
        } else {
            // 首次删除：软删除，仅改为下架状态
            goods.setStatus("OFF_SHELF");
            goodsMapper.updateById(goods);
        }
    }

    /**
     * 彻底删除商品及其关联数据（收藏、评价、订单）
     */
    private void hardDelete(Long goodsId) {
        // 1. 删除该商品的所有收藏记录
        LambdaQueryWrapper<Favorite> favWrapper = new LambdaQueryWrapper<>();
        favWrapper.eq(Favorite::getGoodsId, goodsId);
        favoriteMapper.delete(favWrapper);

        // 2. 查找该商品关联的所有订单
        LambdaQueryWrapper<Order> orderWrapper = new LambdaQueryWrapper<>();
        orderWrapper.eq(Order::getGoodsId, goodsId);
        List<Order> orders = orderMapper.selectList(orderWrapper);

        // 3. 删除这些订单关联的评价
        if (!orders.isEmpty()) {
            List<Long> orderIds = orders.stream().map(Order::getId).toList();
            LambdaQueryWrapper<Review> reviewWrapper = new LambdaQueryWrapper<>();
            reviewWrapper.in(Review::getOrderId, orderIds);
            reviewMapper.delete(reviewWrapper);
        }

        // 4. 删除关联订单
        orderMapper.delete(orderWrapper);

        // 5. 最后删除商品本身
        goodsMapper.deleteById(goodsId);
    }

    @Override
    // 获取商品详情
    public Map<String, Object> getDetail(Long goodsId) {
        Goods goods = goodsMapper.selectById(goodsId);
        if (goods == null) throw new BusinessException(400, "商品不存在");
        goods.setViewCount(goods.getViewCount() + 1);
        goodsMapper.updateById(goods);
        User seller = userMapper.selectById(goods.getSellerId());
        Category category = categoryMapper.selectById(goods.getCategoryId());

        Map<String, Object> result = new HashMap<>();
        result.put("id", goods.getId());
        result.put("title", goods.getTitle());
        result.put("description", goods.getDescription());
        result.put("price", goods.getPrice());
        result.put("originalPrice", goods.getOriginalPrice());
        result.put("images", goods.getImages());
        result.put("categoryId", goods.getCategoryId());
        result.put("categoryName", category != null ? category.getName() : "");
        result.put("status", goods.getStatus());
        result.put("viewCount", goods.getViewCount());
        result.put("createdAt", goods.getCreatedAt());
        result.put("seller", buildSellerVO(seller));
        return result;
    }

    @Override
    // 搜索商品
    public Page<Map<String, Object>> search(GoodsSearchDTO dto) {
        LambdaQueryWrapper<Goods> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Goods::getStatus, "ON_SALE");
        if (dto.getCategoryId() != null) {
            wrapper.eq(Goods::getCategoryId, dto.getCategoryId());
        }
        if (dto.getKeyword() != null && !dto.getKeyword().isBlank()) {
            wrapper.like(Goods::getTitle, dto.getKeyword());
        }
        String sortBy = dto.getSortBy();
        if ("price_asc".equals(sortBy)) {
            wrapper.orderByAsc(Goods::getPrice);
        } else if ("price_desc".equals(sortBy)) {
            wrapper.orderByDesc(Goods::getPrice);
        } else {
            wrapper.orderByDesc(Goods::getCreatedAt);
        }

        Page<Goods> page = new Page<>(dto.getPage(), dto.getSize());
        Page<Goods> goodsPage = goodsMapper.selectPage(page, wrapper);

        List<Goods> records = goodsPage.getRecords();
        Map<Long, User> sellerMap = Collections.emptyMap();
        if (!records.isEmpty()) {
            List<Long> sellerIds = records.stream().map(Goods::getSellerId).distinct().collect(Collectors.toList());
            sellerMap = userMapper.selectBatchIds(sellerIds).stream()
                    .collect(Collectors.toMap(User::getId, u -> u));
        }

        Map<Long, User> finalSellerMap = sellerMap;
        Page<Map<String, Object>> resultPage = new Page<>(dto.getPage(), dto.getSize(), goodsPage.getTotal());
        resultPage.setRecords(records.stream().map(goods -> {
            User seller = finalSellerMap.get(goods.getSellerId());
            Map<String, Object> map = new HashMap<>();
            map.put("id", goods.getId());
            map.put("title", goods.getTitle());
            map.put("price", goods.getPrice());
            map.put("images", goods.getImages());
            map.put("categoryId", goods.getCategoryId());
            map.put("viewCount", goods.getViewCount());
            map.put("createdAt", goods.getCreatedAt());
            map.put("sellerName", seller != null ? seller.getUsername() : "");
            map.put("sellerAvatar", seller != null ? seller.getAvatar() : "");
            return map;
        }).toList());
        return resultPage;
    }

    @Override
    // 获取我的商品列表
    public Page<Map<String, Object>> getMyGoods(Long sellerId, int page, int size) {
        LambdaQueryWrapper<Goods> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Goods::getSellerId, sellerId).orderByDesc(Goods::getCreatedAt);
        Page<Goods> goodsPage = goodsMapper.selectPage(new Page<>(page, size), wrapper);

        Page<Map<String, Object>> resultPage = new Page<>(page, size, goodsPage.getTotal());
        resultPage.setRecords(goodsPage.getRecords().stream().map(g -> {
            Map<String, Object> map = new HashMap<>();
            map.put("id", g.getId());
            map.put("title", g.getTitle());
            map.put("price", g.getPrice());
            map.put("status", g.getStatus());
            map.put("images", g.getImages());
            map.put("viewCount", g.getViewCount());
            map.put("createdAt", g.getCreatedAt());
            return map;
        }).toList());
        return resultPage;
    }
    // 构建卖家信息VO
    private Map<String, Object> buildSellerVO(User seller) {
        Map<String, Object> vo = new HashMap<>();
        if (seller != null) {
            vo.put("id", seller.getId());
            vo.put("username", seller.getUsername());
            vo.put("avatar", seller.getAvatar());
            vo.put("creditScore", seller.getCreditScore());
        }
        return vo;
    }
}
