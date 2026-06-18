<template>
  <div id="app">
    <Navbar />
    <main class="main-content">
      <router-view v-slot="{ Component }">
        <transition name="page-fade" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </main>
    <footer class="app-footer">
      <div class="footer-inner">
        <div class="footer-brand">
          <span class="footer-logo-text">🏫 校园二手交易</span>
          <span class="footer-slogan">让每一件好物都有新归宿</span>
        </div>
        <div class="footer-links">
          <router-link to="/">首页</router-link>
          <router-link to="/publish" v-if="isLoggedIn">发布</router-link>
          <router-link to="/my-orders" v-if="isLoggedIn">订单</router-link>
        </div>
        <div class="footer-copy">
          © 2025 校园二手交易平台 · 安全 · 便捷 · 值得信赖
        </div>
      </div>
    </footer>
  </div>
</template>

<script setup>
import Navbar from './components/Navbar.vue'
import { useAuthStore } from './stores/auth'

const isLoggedIn = useAuthStore().isLoggedIn
</script>

<style scoped>
#app {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

.main-content {
  flex: 1;
  padding-bottom: 20px;
}

/* ===== 页面切换动画 ===== */
.page-fade-enter-active,
.page-fade-leave-active {
  transition: opacity 0.25s ease, transform 0.25s ease;
}

.page-fade-enter-from {
  opacity: 0;
  transform: translateY(10px);
}

.page-fade-leave-to {
  opacity: 0;
  transform: translateY(-10px);
}

/* ===== 页脚 ===== */
.app-footer {
  background: #fff;
  border-top: 1px solid var(--color-border);
  padding: 28px 20px;
  margin-top: auto;
}

.footer-inner {
  max-width: 1240px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}

.footer-brand {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
}

.footer-logo-text {
  font-size: 16px;
  font-weight: 700;
  color: var(--color-text-primary);
}

.footer-slogan {
  font-size: 13px;
  color: var(--color-text-secondary);
}

.footer-links {
  display: flex;
  gap: 24px;
}

.footer-links a {
  font-size: 13px;
  color: var(--color-text-secondary);
  transition: color var(--transition-fast);
}

.footer-links a:hover {
  color: var(--color-primary);
}

.footer-copy {
  font-size: 12px;
  color: var(--color-text-placeholder);
}
</style>
