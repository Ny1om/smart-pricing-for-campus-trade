package com.campus.trade.dto;

import lombok.Data;

@Data
public class GoodsSearchDTO {
    private String keyword;
    private Long categoryId;
    private String sortBy;
    private Integer page = 1;
    private Integer size = 12;
}
