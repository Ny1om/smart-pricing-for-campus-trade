package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.common.BusinessException;
import com.campus.trade.dto.MessageDTO;
import com.campus.trade.entity.Message;
import com.campus.trade.entity.Order;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.MessageMapper;
import com.campus.trade.mapper.OrderMapper;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.MessageService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.*;
import java.util.stream.Collectors;

@Service
public class MessageServiceImpl implements MessageService {

    @Autowired
    private MessageMapper messageMapper;
    @Autowired
    private OrderMapper orderMapper;
    @Autowired
    private UserMapper userMapper;

    @Override
    @Transactional
    public void send(Long senderId, MessageDTO dto) {
        Order order = orderMapper.selectById(dto.getOrderId());
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!"CONFIRMED".equals(order.getStatus())) throw new BusinessException(400, "双方确认后才可以发送消息");
        if (!order.getBuyerId().equals(senderId) && !order.getSellerId().equals(senderId)) {
            throw new BusinessException(403, "无权操作");
        }

        Message message = new Message();
        message.setOrderId(dto.getOrderId());
        message.setSenderId(senderId);
        message.setContent(dto.getContent());
        message.setIsRead(0);
        messageMapper.insert(message);
    }

    @Override
    public List<Map<String, Object>> getMessages(Long userId, Long orderId) {
        Order order = orderMapper.selectById(orderId);
        if (order == null) throw new BusinessException(400, "订单不存在");
        if (!order.getBuyerId().equals(userId) && !order.getSellerId().equals(userId)) {
            throw new BusinessException(403, "无权查看");
        }

        LambdaQueryWrapper<Message> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Message::getOrderId, orderId).orderByAsc(Message::getCreatedAt);
        List<Message> messages = messageMapper.selectList(wrapper);

        // 标记对方的消息为已读
        List<Message> toMark = messages.stream()
                .filter(m -> !m.getSenderId().equals(userId) && (m.getIsRead() == null || m.getIsRead() == 0))
                .collect(Collectors.toList());
        if (!toMark.isEmpty()) {
            toMark.forEach(m -> m.setIsRead(1));
            toMark.forEach(messageMapper::updateById);
        }

        if (messages.isEmpty()) return Collections.emptyList();

        Set<Long> senderIds = messages.stream().map(Message::getSenderId).collect(Collectors.toSet());
        Map<Long, User> userMap = userMapper.selectBatchIds(new ArrayList<>(senderIds)).stream()
                .collect(Collectors.toMap(User::getId, u -> u));

        List<Map<String, Object>> result = new ArrayList<>();
        for (Message msg : messages) {
            User sender = userMap.get(msg.getSenderId());
            Map<String, Object> map = new HashMap<>();
            map.put("id", msg.getId());
            map.put("orderId", msg.getOrderId());
            map.put("senderId", msg.getSenderId());
            map.put("senderName", sender != null ? sender.getUsername() : "");
            map.put("content", msg.getContent());
            map.put("isRead", msg.getIsRead() != null ? msg.getIsRead() : 0);
            map.put("createdAt", msg.getCreatedAt());
            result.add(map);
        }
        return result;
    }
}
