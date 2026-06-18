package com.campus.trade.controller;

import com.campus.trade.common.BusinessException;
import com.campus.trade.common.Result;
import com.campus.trade.entity.User;
import com.campus.trade.mapper.UserMapper;
import com.campus.trade.service.CategoryService;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/api/category")
public class CategoryController {

    @Autowired
    private CategoryService categoryService;
    @Autowired
    private UserMapper userMapper;
    // 检查当前用户是否是管理员，只有管理员才能进行分类的增删改操作
    private void checkAdmin(HttpServletRequest request) {
        Long userId = (Long) request.getAttribute("userId");
        if (userId == null) {
            throw new BusinessException(401, "请先登录");
        }
        User user = userMapper.selectById(userId);
        if (user == null || !"ADMIN".equals(user.getRole())) {
            throw new BusinessException(403, "仅管理员可操作");
        }
    }

    @GetMapping
    public Result<?> list() {
        return Result.success(categoryService.listAll());
    }

    @PostMapping
    public Result<?> add(@RequestBody Map<String, String> body, HttpServletRequest request) {
        checkAdmin(request);
        categoryService.add(body.get("name"));
        return Result.success();
    }

    @PutMapping("/{id}")
    public Result<?> update(@PathVariable Long id, @RequestBody Map<String, String> body, HttpServletRequest request) {
        checkAdmin(request);
        categoryService.update(id, body.get("name"));
        return Result.success();
    }

    @DeleteMapping("/{id}")
    public Result<?> delete(@PathVariable Long id, HttpServletRequest request) {
        checkAdmin(request);
        categoryService.delete(id);
        return Result.success();
    }
}
