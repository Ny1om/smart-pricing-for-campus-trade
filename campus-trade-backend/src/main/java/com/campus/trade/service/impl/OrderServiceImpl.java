package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.common.BusinessException;
import com.campus.trade.dto.OrderCreateDTO;
import com.campus.trade.entity.Goods;
import com.campus.trade.entity.Order;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.GoodsMapper;
import com.campus.trade.mapper.OrderMapper;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.OrderService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.stream.Collectors;

@Service
public class OrderServiceImpl implements OrderService {

    @Autowired
    private OrderMapper orderMapper;
    @Autowired
    private GoodsMapper goodsMapper;
    @Autowired
    private UserMapper userMapper;

    @Override
    @Transactional
    public void create(Long buyerId, OrderCreateDTO dto) {
        Goods goods = goodsMapper.selectById(dto.getGoodsId());
        if (goods == null) throw new BusinessException(400, "商品不存在");
        if (!"ON_SALE".equals(goods.getStatus())) throw new BusinessException(400, "商品已下架或已售出");
        if (goods.getSellerId().equals(buyerId)) throw new BusinessException(400, "不能购买自己的商品");

        goods.setStatus("SOLD");
        goodsMapper.updateById(goods);

        Order order = new Order();
        order.setOrderNo(generateOrderNo());
        order.setGoodsId(goods.getId());
        order.setBuyerId(buyerId);
        order.setSellerId(goods.getSellerId());
        order.setStatus("PENDING");
        order.setRemark(dto.getRemark() != null ? dto.getRemark() : "");
        orderMapper.insert(order);
    }

    @Override
    @Transactional
    public void cancel(Long userId, Long orderId) {
        Order order = orderMapper.selectById(orderId);
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!order.getBuyerId().equals(userId) && !order.getSellerId().equals(userId)) {
            throw new BusinessException(403, "无权操作");
        }
        if (!"PENDING".equals(order.getStatus())) throw new BusinessException(400, "当前状态不可取消");
        order.setStatus("CANCELLED");
        order.setBuyerConfirmed(0);
        order.setSellerConfirmed(0);
        orderMapper.updateById(order);

        Goods goods = goodsMapper.selectById(order.getGoodsId());
        goods.setStatus("ON_SALE");
        goodsMapper.updateById(goods);
    }

    @Override
    @Transactional
    public void confirm(Long userId, Long orderId) {
        Order order = orderMapper.selectById(orderId);
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!"PENDING".equals(order.getStatus())) throw new BusinessException(400, "当前状态不可确认");
        if (!order.getSellerId().equals(userId)) throw new BusinessException(403, "只有卖家可以确认交易");

        order.setSellerConfirmed(1);
        order.setStatus("CONFIRMED");
        orderMapper.updateById(order);
    }

    @Override
    @Transactional
    public void complete(Long userId, Long orderId) {
        Order order = orderMapper.selectById(orderId);
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!order.getBuyerId().equals(userId) && !order.getSellerId().equals(userId)) {
            throw new BusinessException(403, "无权操作");
        }
        if (!"CONFIRMED".equals(order.getStatus())) throw new BusinessException(400, "双方确认后才可以完成交易");
        order.setStatus("COMPLETED");
        orderMapper.updateById(order);
    }

    @Override
    public List<Map<String, Object>> getMyOrders(Long userId, String role) {
        LambdaQueryWrapper<Order> wrapper = new LambdaQueryWrapper<>();
        if ("buyer".equals(role)) {
            wrapper.eq(Order::getBuyerId, userId);
        } else {
            wrapper.eq(Order::getSellerId, userId);
        }
        wrapper.orderByDesc(Order::getCreatedAt);
        List<Order> orders = orderMapper.selectList(wrapper);
        if (orders.isEmpty()) return Collections.emptyList();

        List<Long> goodsIds = orders.stream().map(Order::getGoodsId).distinct().collect(Collectors.toList());
        Map<Long, Goods> goodsMap = goodsMapper.selectBatchIds(goodsIds).stream()
                .collect(Collectors.toMap(Goods::getId, g -> g));

        Set<Long> userIds = new HashSet<>();
        orders.forEach(o -> { userIds.add(o.getBuyerId()); userIds.add(o.getSellerId()); });
        Map<Long, User> userMap = userMapper.selectBatchIds(new ArrayList<>(userIds)).stream()
                .collect(Collectors.toMap(User::getId, u -> u));

        List<Map<String, Object>> result = new ArrayList<>();
        for (Order order : orders) {
            Goods goods = goodsMap.get(order.getGoodsId());
            User buyer = userMap.get(order.getBuyerId());
            User seller = userMap.get(order.getSellerId());

            Map<String, Object> map = new HashMap<>();
            map.put("id", order.getId());
            map.put("orderNo", order.getOrderNo());
            map.put("goodsId", order.getGoodsId());
            map.put("goodsTitle", goods != null ? goods.getTitle() : "");
            map.put("goodsPrice", goods != null ? goods.getPrice() : 0);
            map.put("goodsImages", goods != null ? goods.getImages() : "");
            map.put("status", order.getStatus());
            map.put("remark", order.getRemark());
            map.put("buyerConfirmed", order.getBuyerConfirmed() != null ? order.getBuyerConfirmed() : 0);
            map.put("sellerConfirmed", order.getSellerConfirmed() != null ? order.getSellerConfirmed() : 0);
            map.put("createdAt", order.getCreatedAt());
            map.put("buyerName", buyer != null ? buyer.getUsername() : "");
            map.put("sellerName", seller != null ? seller.getUsername() : "");
            result.add(map);
        }
        return result;
    }

    private String generateOrderNo() {
        return LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMddHHmmss"))
                + String.format("%06d", new Random().nextInt(1000000));
    }
}
