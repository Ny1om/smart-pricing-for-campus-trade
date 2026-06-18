package com.campus.trade.service.impl;

import com.campus.trade.common.BusinessException;
import com.campus.trade.entity.Category;
import com.campus.trade.mapper.CategoryMapper;
import com.campus.trade.service.CategoryService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class CategoryServiceImpl implements CategoryService {

    @Autowired
    private CategoryMapper categoryMapper;
    // 列出所有分类
    @Override
    public List<Category> listAll() {
        return categoryMapper.selectList(null);
    }

    @Override
    public void add(String name) {
        Category category = new Category();
        category.setName(name);
        categoryMapper.insert(category);
    }

    @Override
    public void update(Long id, String name) {
        Category category = categoryMapper.selectById(id);
        if (category == null) throw new BusinessException(400, "分类不存在");
        category.setName(name);
        categoryMapper.updateById(category);
    }

    @Override
    public void delete(Long id) {
        categoryMapper.deleteById(id);
    }
}
