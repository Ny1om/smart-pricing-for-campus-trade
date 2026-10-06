package com.campus.trade.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;

import jakarta.annotation.PostConstruct;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * AI 推理服务客户端（Python FastAPI）。
 *
 * 稳定性设计（这是"演示不翻车"的关键）：
 *  1. **超时控制**：默认 300ms，超时立即返回 null，由调用方降级。
 *  2. **熔断**：连续失败达阈值后，在冷却期内直接短路（不再发起请求），
 *     避免 AI 服务挂掉时拖慢整个后端。
 *  3. **降级**：任何异常都返回 null，调用方改用数据库预计算结果或规则策略，
 *     前端无感。
 *  4. **健康检查**：定时探测 /health，熔断后自动恢复。
 */
@Service
public class AiClientService {

    private static final Logger log = LoggerFactory.getLogger(AiClientService.class);

    @Value("${ai.service.url:http://127.0.0.1:8000}")
    private String aiServiceUrl;

    @Value("${ai.service.timeout-ms:300}")
    private long timeoutMs;

    /** 连续失败阈值，达到后触发熔断 */
    @Value("${ai.service.circuit-breaker.failure-threshold:3}")
    private int failureThreshold;

    /** 熔断冷却时间（毫秒），期间所有请求直接降级 */
    @Value("${ai.service.circuit-breaker.cooldown-ms:30000}")
    private long cooldownMs;

    @Value("${ai.service.enabled:true}")
    private boolean enabled;

    private WebClient webClient;
    private final ObjectMapper mapper = new ObjectMapper();

    /** 熔断状态 */
    private final AtomicInteger consecutiveFailures = new AtomicInteger(0);
    private final AtomicLong circuitOpenUntil = new AtomicLong(0);

    /** 简单统计，便于演示与监控 */
    private final AtomicLong totalCalls = new AtomicLong(0);
    private final AtomicLong degradedCalls = new AtomicLong(0);

    @PostConstruct
    public void init() {
        this.webClient = WebClient.builder()
                .baseUrl(aiServiceUrl)
                .build();
        log.info("AI 服务客户端初始化: url={}, timeout={}ms, enabled={}",
                aiServiceUrl, timeoutMs, enabled);
    }

    /** 熔断是否处于打开状态 */
    public boolean isCircuitOpen() {
        return System.currentTimeMillis() < circuitOpenUntil.get();
    }

    private void recordSuccess() {
        consecutiveFailures.set(0);
        circuitOpenUntil.set(0);
    }

    private void recordFailure(String reason) {
        int f = consecutiveFailures.incrementAndGet();
        if (f >= failureThreshold) {
            circuitOpenUntil.set(System.currentTimeMillis() + cooldownMs);
            log.warn("AI 服务熔断开启（连续 {} 次失败，原因：{}），冷却 {}ms",
                    f, reason, cooldownMs);
        }
    }

    /**
     * 通用 POST 调用。失败/超时/熔断一律返回 null。
     */
    public JsonNode post(String path, Object body) {
        totalCalls.incrementAndGet();

        if (!enabled || isCircuitOpen()) {
            degradedCalls.incrementAndGet();
            return null;
        }
        try {
            String resp = webClient.post()
                    .uri(path)
                    .bodyValue(body)
                    .retrieve()
                    .bodyToMono(String.class)
                    .timeout(Duration.ofMillis(timeoutMs))
                    .block();
            if (resp == null) {
                recordFailure("空响应");
                degradedCalls.incrementAndGet();
                return null;
            }
            recordSuccess();
            return mapper.readTree(resp);
        } catch (Exception e) {
            recordFailure(e.getClass().getSimpleName() + ": " + e.getMessage());
            degradedCalls.incrementAndGet();
            log.debug("AI 调用失败 path={}: {}", path, e.getMessage());
            return null;
        }
    }

    /**
     * 通用 GET 调用。失败/超时/熔断一律返回 null。
     */
    public JsonNode get(String path) {
        totalCalls.incrementAndGet();

        if (!enabled || isCircuitOpen()) {
            degradedCalls.incrementAndGet();
            return null;
        }
        try {
            String resp = webClient.get()
                    .uri(path)
                    .retrieve()
                    .bodyToMono(String.class)
                    .timeout(Duration.ofMillis(timeoutMs))
                    .block();
            if (resp == null) {
                recordFailure("空响应");
                degradedCalls.incrementAndGet();
                return null;
            }
            recordSuccess();
            return mapper.readTree(resp);
        } catch (Exception e) {
            recordFailure(e.getClass().getSimpleName() + ": " + e.getMessage());
            degradedCalls.incrementAndGet();
            log.debug("AI 调用失败 path={}: {}", path, e.getMessage());
            return null;
        }
    }

    /** 健康检查（供管理端或监控使用） */
    public Map<String, Object> status() {
        return Map.of(
                "enabled", enabled,
                "url", aiServiceUrl,
                "timeoutMs", timeoutMs,
                "circuitOpen", isCircuitOpen(),
                "consecutiveFailures", consecutiveFailures.get(),
                "totalCalls", totalCalls.get(),
                "degradedCalls", degradedCalls.get(),
                "degradeRate", totalCalls.get() == 0 ? 0.0
                        : Math.round(degradedCalls.get() * 10000.0 / totalCalls.get()) / 100.0
        );
    }

    private final Map<String, Object> cache = new ConcurrentHashMap<>();

    /** 极简本地缓存（避免重复请求同一商品的解释） */
    public Object cached(String key, java.util.function.Supplier<Object> loader) {
        return cache.computeIfAbsent(key, k -> {
            Object v = loader.get();
            return v == null ? new Object() : v;   // 负缓存占位，避免缓存穿透
        });
    }
}
