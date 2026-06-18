package com.campus.trade.controller;

import com.campus.trade.common.BusinessException;
import com.campus.trade.common.Result;
import com.campus.trade.dto.LoginDTO;
import com.campus.trade.dto.RegisterDTO;
import com.campus.trade.entity.User;
import com.campus.trade.service.FileService;
import com.campus.trade.service.UserService;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

@RestController   //标注这是一个RESTful风格的控制器，返回JSON数据
@RequestMapping("/api/user")  //定义这个控制器的基础URL路径，所有方法的URL都以/api/user开头
public class UserController {
    // 注入UserService和FileService，UserService负责处理用户相关的业务逻辑，FileService负责处理文件上传等相关逻辑
    @Autowired
    private UserService userService;
    @Autowired
    private FileService fileService;
    // 用户登录，登录成功返回token和用户信息
    @PostMapping("/login")
    public Result<?> login(@Valid @RequestBody LoginDTO dto) {
        return Result.success(userService.login(dto));
    }
    // 用户注册，注册成功后直接登录，返回token和用户信息
    @PostMapping("/register")
    public Result<?> register(@Valid @RequestBody RegisterDTO dto) {
        userService.register(dto);
        return Result.success();
    }
    // 获取用户信息，返回用户信息但不包含密码
    @GetMapping("/profile")
    public Result<?> profile(HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        return Result.success(userService.getProfile(userId));
    }

    // 更新用户信息，返回更新后的用户信息
    @PutMapping("/profile")
    public Result<?> updateProfile(@RequestBody User user, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        userService.updateProfile(userId, user);
        return Result.success();
    }
    // 更新用户头像，返回新的头像URL
    @PostMapping("/avatar")
    public Result<?> uploadAvatar(@RequestParam("file") MultipartFile file, HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        String url = fileService.upload(file);
        userService.updateAvatar(userId, url);
        return Result.success(url);
    }
}
