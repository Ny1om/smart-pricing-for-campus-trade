package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.common.BusinessException;
import com.campus.trade.entity.Favorite;
import com.campus.trade.entity.Goods;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.FavoriteMapper;
import com.campus.trade.mapper.GoodsMapper;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.FavoriteService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.stream.Collectors;

@Service
public class FavoriteServiceImpl implements FavoriteService {

    @Autowired
    private FavoriteMapper favoriteMapper;
    @Autowired
    private GoodsMapper goodsMapper;
    @Autowired
    private UserMapper userMapper;

    @Override
    public void add(Long userId, Long goodsId) {
        Goods goods = goodsMapper.selectById(goodsId);
        if (goods == null) throw new BusinessException(400, "商品不存在");
        if (isFavorited(userId, goodsId)) throw new BusinessException(400, "已收藏过该商品");
        Favorite f = new Favorite();
        f.setUserId(userId);
        f.setGoodsId(goodsId);
        favoriteMapper.insert(f);
    }

    @Override
    public void remove(Long userId, Long goodsId) {
        LambdaQueryWrapper<Favorite> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Favorite::getUserId, userId).eq(Favorite::getGoodsId, goodsId);
        favoriteMapper.delete(wrapper);
    }

    @Override
    public List<Map<String, Object>> listByUser(Long userId) {
        LambdaQueryWrapper<Favorite> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Favorite::getUserId, userId).orderByDesc(Favorite::getCreatedAt);
        List<Favorite> favorites = favoriteMapper.selectList(wrapper);
        if (favorites.isEmpty()) return Collections.emptyList();

        List<Long> goodsIds = favorites.stream().map(Favorite::getGoodsId).collect(Collectors.toList());
        List<Goods> goodsList = goodsMapper.selectBatchIds(goodsIds);
        Map<Long, Goods> goodsMap = goodsList.stream().collect(Collectors.toMap(Goods::getId, g -> g));

        List<Long> sellerIds = goodsList.stream().map(Goods::getSellerId).distinct().collect(Collectors.toList());
        Map<Long, User> userMap = Collections.emptyMap();
        if (!sellerIds.isEmpty()) {
            userMap = userMapper.selectBatchIds(sellerIds).stream()
                    .collect(Collectors.toMap(User::getId, u -> u));
        }

        List<Map<String, Object>> result = new ArrayList<>();
        for (Favorite f : favorites) {
            Goods g = goodsMap.get(f.getGoodsId());
            if (g == null) continue;
            User seller = userMap.get(g.getSellerId());
            Map<String, Object> map = new HashMap<>();
            map.put("id", f.getId());
            map.put("goodsId", g.getId());
            map.put("title", g.getTitle());
            map.put("price", g.getPrice());
            map.put("images", g.getImages());
            map.put("status", g.getStatus());
            map.put("sellerName", seller != null ? seller.getUsername() : "");
            map.put("createdAt", f.getCreatedAt());
            result.add(map);
        }
        return result;
    }

    @Override
    public boolean isFavorited(Long userId, Long goodsId) {
        LambdaQueryWrapper<Favorite> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Favorite::getUserId, userId).eq(Favorite::getGoodsId, goodsId);
        return favoriteMapper.selectCount(wrapper) > 0;
    }
}
