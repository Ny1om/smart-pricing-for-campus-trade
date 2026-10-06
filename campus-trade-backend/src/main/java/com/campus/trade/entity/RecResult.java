package com.campus.trade.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 离线推荐结果
 * 对应表 rec_result
 */
@Data
@TableName("rec_result")
public class RecResult {
    @TableId(type = IdType.AUTO)
    private Long id;
    private Long userId;
    /** 场景：HOME / SIMILAR */
    private String scene;
    private Long goodsId;
    private Integer rankNo;
    private Double score;
    private String recallSource;
    private String modelVersion;
    private LocalDateTime expireAt;
}
