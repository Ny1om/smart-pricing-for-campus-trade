package com.campus.trade.service;

import com.campus.trade.dto.OrderCreateDTO;

import java.util.List;
import java.util.Map;

public interface OrderService {
    void create(Long buyerId, OrderCreateDTO dto);
    void cancel(Long userId, Long orderId);
    void confirm(Long userId, Long orderId);
    void complete(Long userId, Long orderId);
    List<Map<String, Object>> getMyOrders(Long userId, String role);
}
