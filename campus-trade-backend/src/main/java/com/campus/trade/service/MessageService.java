package com.campus.trade.service;

import com.campus.trade.dto.MessageDTO;

import java.util.List;
import java.util.Map;

public interface MessageService {
    void send(Long senderId, MessageDTO dto);
    List<Map<String, Object>> getMessages(Long userId, Long orderId);
}
