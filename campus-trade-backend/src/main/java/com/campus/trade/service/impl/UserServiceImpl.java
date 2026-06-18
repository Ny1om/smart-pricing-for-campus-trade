package com.campus.trade.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.campus.trade.common.BusinessException;
import com.campus.trade.dto.LoginDTO;
import com.campus.trade.dto.RegisterDTO;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.UserService;
import com.campus.trade.util.JwtUtils;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.util.DigestUtils;

import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

@Service
public class UserServiceImpl implements UserService {

    @Autowired
    private UserMapper userMapper;
    @Autowired
    private JwtUtils jwtUtils;

    @Override
    // 用户登录，登录成功返回token和用户信息
    public Map<String, Object> login(LoginDTO dto) {
        User user = userMapper.selectOne(new LambdaQueryWrapper<User>()
                .eq(User::getStudentId, dto.getStudentId()));
        if (user == null) {
            throw new BusinessException(400, "学号未注册");
        }
        String encrypted = DigestUtils.md5DigestAsHex(dto.getPassword().getBytes(StandardCharsets.UTF_8));
        if (!encrypted.equals(user.getPassword())) {
            throw new BusinessException(400, "密码错误");
        }
        String token = jwtUtils.generateToken(user.getId(), user.getStudentId());
        Map<String, Object> result = new HashMap<>();
        result.put("token", token);
        result.put("user", buildUserVO(user));
        return result;
    }

    @Override
    // 用户注册，注册成功后直接登录，返回token和用户信息
    public void register(RegisterDTO dto) {
        User exist = userMapper.selectOne(new LambdaQueryWrapper<User>()
                .eq(User::getStudentId, dto.getStudentId()));
        if (exist != null) {
            throw new BusinessException(400, "该学号已注册");
        }
        User user = new User();
        user.setStudentId(dto.getStudentId());
        user.setUsername(dto.getUsername());
        user.setPassword(DigestUtils.md5DigestAsHex(dto.getPassword().getBytes(StandardCharsets.UTF_8)));
        user.setPhone(dto.getPhone() != null ? dto.getPhone() : "");
        user.setRole("USER");
        user.setCreditScore(100);
        userMapper.insert(user);
    }

    @Override
    // 获取用户信息，返回用户信息但不包含密码
    public User getProfile(Long userId) {
        User user = userMapper.selectById(userId);
        if (user == null) {
            throw new BusinessException(404, "用户不存在，请重新登录");
        }
        user.setPassword(null);
        return user;
    }

    @Override
    // 更新用户信息，允许更新用户名、电话和密码，更新后返回最新的用户信息
    public void updateProfile(Long userId, User updated) {
        User user = userMapper.selectById(userId);
        if (updated.getUsername() != null) user.setUsername(updated.getUsername());
        if (updated.getPhone() != null) user.setPhone(updated.getPhone());
        if (updated.getPassword() != null && !updated.getPassword().isEmpty()) {
            user.setPassword(DigestUtils.md5DigestAsHex(updated.getPassword().getBytes(StandardCharsets.UTF_8)));
        }
        userMapper.updateById(user);
    }

    @Override
    // 更新用户头像
    public void updateAvatar(Long userId, String avatarUrl) {
        User user = userMapper.selectById(userId);
        user.setAvatar(avatarUrl);
        userMapper.updateById(user);
    }
    // 获取用户信息的VO对象，包含用户的基本信息但不包含密码
    private Map<String, Object> buildUserVO(User user) {
        Map<String, Object> vo = new HashMap<>();
        vo.put("id", user.getId());
        vo.put("studentId", user.getStudentId());
        vo.put("username", user.getUsername());
        vo.put("phone", user.getPhone());
        vo.put("avatar", user.getAvatar());
        vo.put("role", user.getRole());
        vo.put("creditScore", user.getCreditScore());
        return vo;
    }
}
