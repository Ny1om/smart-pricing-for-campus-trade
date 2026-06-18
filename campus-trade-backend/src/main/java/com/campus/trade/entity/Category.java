package com.campus.trade.entity;

import com.baomidou.mybatisplus.annotation.*;
import lombok.Data;
import java.time.LocalDateTime;

@Data
@TableName("category")
public class Category {
    @TableId(type = IdType.AUTO)
    private Long id;// 分类ID
    private String name;// 分类名称
    @TableField(fill = FieldFill.INSERT)
    private LocalDateTime createdAt;// 创建时间，自动填充
}
