package com.campus.trade.controller;

import com.campus.trade.common.Result;
import com.campus.trade.dto.MessageDTO;
import com.campus.trade.service.MessageService;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/message")
public class MessageController {

    @Autowired
    private MessageService messageService;

    @PostMapping
    public Result<?> send(@Valid @RequestBody MessageDTO dto, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        messageService.send(userId, dto);
        return Result.success();
    }

    @GetMapping("/{orderId}")
    public Result<?> getMessages(@PathVariable Long orderId, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(messageService.getMessages(userId, orderId));
    }
}
