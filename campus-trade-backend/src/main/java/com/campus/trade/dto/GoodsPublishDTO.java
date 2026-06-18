package com.campus.trade.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import lombok.Data;
import java.math.BigDecimal;

@Data
public class GoodsPublishDTO {
    @NotBlank(message = "标题不能为空")
    private String title;
    private String description;
    @NotNull(message = "价格不能为空")
    private BigDecimal price;
    private BigDecimal originalPrice;
    @NotNull(message = "分类不能为空")
    private Long categoryId;
    private String images;
}
