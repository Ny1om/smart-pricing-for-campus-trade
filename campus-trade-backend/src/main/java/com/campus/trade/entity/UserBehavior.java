package com.campus.trade.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户行为埋点
 * 对应表 user_behavior
 *
 * 说明：position 与 scene 字段是推荐系统位置偏差校正（IPS/DR）的关键输入，
 * modelVersion 用于模型效果归因。
 */
@Data
@TableName("user_behavior")
public class UserBehavior {
    @TableId(type = IdType.AUTO)
    private Long id;
    private Long userId;
    private Long goodsId;
    /** EXPOSE / CLICK / FAVORITE / ORDER */
    private String event;
    /** 该商品在列表中的位置（从 0 开始） */
    private Integer position;
    /** HOME / SEARCH / DETAIL / SIMILAR */
    private String scene;
    private String modelVersion;
    private LocalDateTime createdAt;
}
