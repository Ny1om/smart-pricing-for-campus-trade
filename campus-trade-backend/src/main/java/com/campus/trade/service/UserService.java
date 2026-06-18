package com.campus.trade.service;

import com.campus.trade.dto.LoginDTO;
import com.campus.trade.dto.RegisterDTO;
import com.campus.trade.entity.User;

import java.util.Map;

public interface UserService {
    Map<String, Object> login(LoginDTO dto);
    void register(RegisterDTO dto);
    User getProfile(Long userId);
    void updateProfile(Long userId, User user);
    void updateAvatar(Long userId, String avatarUrl);
}
