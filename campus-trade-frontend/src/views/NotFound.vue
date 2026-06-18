<template>
  <div class="not-found-page">
    <div class="not-found-card">
      <div class="not-found-icon">
        <span class="not-found-emoji">🔍</span>
      </div>
      <h1 class="not-found-code">404</h1>
      <p class="not-found-text">哎呀，页面走丢了</p>
      <p class="not-found-hint">你访问的页面不存在，可能已被删除或地址有误</p>
      <el-button type="primary" size="large" @click="$router.push('/')" round class="back-btn">
        <el-icon><HomeFilled /></el-icon> 返回首页
      </el-button>
    </div>
  </div>
</template>

<script setup>
import { HomeFilled } from '@element-plus/icons-vue'
</script>

<style scoped>
.not-found-page {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: calc(100vh - 160px);
  padding: 40px 20px;
}

.not-found-card {
  text-align: center;
  background: #fff;
  padding: 60px 80px;
  border-radius: var(--radius-xl);
  box-shadow: var(--shadow-sm);
}

.not-found-icon {
  margin-bottom: 16px;
}

.not-found-emoji {
  font-size: 72px;
  display: block;
  animation: floatBubble 3s ease-in-out infinite;
}

@keyframes floatBubble {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-16px); }
}

.not-found-code {
  font-size: 80px;
  font-weight: 900;
  background: linear-gradient(135deg, #FF9500, #FF4757);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  line-height: 1;
  margin-bottom: 12px;
}

.not-found-text {
  font-size: 20px;
  font-weight: 600;
  color: var(--color-text-primary);
  margin-bottom: 8px;
}

.not-found-hint {
  font-size: 14px;
  color: var(--color-text-secondary);
  margin-bottom: 28px;
}

.back-btn {
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  font-weight: 600;
  padding: 12px 32px;
  box-shadow: 0 4px 16px rgba(255, 149, 0, 0.3);
}

.back-btn:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 24px rgba(255, 149, 0, 0.45) !important;
}
</style>
