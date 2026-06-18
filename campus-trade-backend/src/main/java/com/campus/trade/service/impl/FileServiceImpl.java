package com.campus.trade.service.impl;

import com.campus.trade.common.BusinessException;
import com.campus.trade.service.FileService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.UUID;

@Service
public class FileServiceImpl implements FileService {

    @Value("${upload.path}")
    private String uploadPath;

    @Override
    public String upload(MultipartFile file) {
        if (file == null || file.isEmpty()) {
            throw new BusinessException(400, "文件为空");
        }
        String originalName = file.getOriginalFilename();
        String ext = "";
        if (originalName != null && originalName.contains(".")) {
            ext = originalName.substring(originalName.lastIndexOf(".")).toLowerCase();
        }
        if (!ext.matches("\\.(jpg|jpeg|png|gif|webp|bmp)$")) {
            throw new BusinessException(400, "仅支持 jpg/jpeg/png/gif/webp/bmp 格式图片，当前文件: " + (originalName != null ? originalName : "未知"));
        }

        String filename = UUID.randomUUID().toString() + ext;

        try {
            // Resolve absolute path to ensure the directory is always found
            Path uploadDir = Paths.get(uploadPath).toAbsolutePath().normalize();
            Files.createDirectories(uploadDir);

            Path targetFile = uploadDir.resolve(filename);
            file.transferTo(targetFile.toFile());

            return "/uploads/" + filename;
        } catch (IOException e) {
            throw new BusinessException("文件保存失败: " + e.getMessage());
        }
    }
}
