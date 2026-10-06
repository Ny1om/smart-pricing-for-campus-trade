package com.campus.trade.config;

import com.campus.trade.service.AiClientService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.scheduling.annotation.Async;
import org.springframework.stereotype.Component;

/**
 * AI 服务预热
 *
 * 问题背景（集成测试发现）：
 *   后端刚启动后的**第一个** AI 调用耗时 324ms，超过 300ms 超时阈值而被降级，
 *   之后的调用稳定在 5~10ms。
 *
 *   根因不是 Python 侧（实测 Python 冷启动仅 8ms），而是 Java 侧 WebClient 的
 *   惰性初始化：Reactor Netty 连接池、DNS 解析、TCP 握手都在首次请求时才发生。
 *
 * 后果：生产环境每次重启后端，第一个用户请求都会拿到降级结果（体验劣化，
 *       且会被误判为"AI 服务不可用"）。
 *
 * 方案：应用启动完成后（ApplicationReadyEvent）异步发起一次预热调用，
 *       把连接建立、TLS/握手、Python 侧首次推理的开销全部前置到启动阶段。
 *       预热失败不影响启动（AI 服务可能尚未就绪），仅记录日志。
 */
@Component
public class AiWarmupRunner {

    private static final Logger log = LoggerFactory.getLogger(AiWarmupRunner.class);

    @Autowired
    private AiClientService aiClient;

    @EventListener(ApplicationReadyEvent.class)
    @Async
    public void warmup() {
        // 稍微等待，给 AI 服务留出启动时间（若两者同时启动）
        try {
            Thread.sleep(2000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return;
        }

        long t0 = System.currentTimeMillis();
        boolean ok = false;
        // 最多重试 3 次，间隔递增
        for (int attempt = 1; attempt <= 3 && !ok; attempt++) {
            try {
                var health = aiClient.get("/health");
                if (health != null) {
                    // 预热定价推理路径（这是发布页会调用的接口）
                    var req = new java.util.LinkedHashMap<String, Object>();
                    req.put("category_id", 2);
                    req.put("original_price", 5999);
                    req.put("use_months", 8);
                    req.put("condition_rank", 2);
                    req.put("has_accessory", 1);
                    req.put("brand_known", 1);
                    req.put("image_count", 3);
                    req.put("seller_credit", 100);
                    req.put("publish_month", java.time.LocalDate.now().getMonthValue());
                    req.put("title", "预热请求 联想小新笔记本电脑 九成新");
                    req.put("description", "预热用描述文本");
                    var r = aiClient.post("/predict/price", req);
                    ok = r != null;
                }
            } catch (Exception e) {
                log.debug("AI 预热第 {} 次尝试失败: {}", attempt, e.getMessage());
            }
            if (!ok) {
                try {
                    Thread.sleep(1000L * attempt);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return;
                }
            }
        }

        long cost = System.currentTimeMillis() - t0;
        if (ok) {
            log.info("AI 服务预热完成（耗时 {}ms），首个业务请求将直接走在线推理", cost);
        } else {
            log.warn("AI 服务预热未成功（耗时 {}ms），将自动使用降级路径。"
                    + "这通常是 AI 服务未启动，不影响系统可用性。", cost);
        }
    }
}
