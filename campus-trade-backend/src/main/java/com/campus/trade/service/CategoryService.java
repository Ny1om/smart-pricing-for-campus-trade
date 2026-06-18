package com.campus.trade.service;

import com.campus.trade.entity.Category;

import java.util.List;

public interface CategoryService {
    List<Category> listAll();// 列出所有分类
    void add(String name);// 添加分类
    void update(Long id, String name);// 更新分类名称
    void delete(Long id);// 删除分类
}
