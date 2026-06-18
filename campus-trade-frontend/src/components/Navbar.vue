<template>
  <header class="navbar" :class="{ 'navbar-scrolled': scrolled }">
    <div class="navbar-inner">
      <!-- 左侧品牌区 -->
      <div class="nav-left">
        <router-link to="/" class="brand">
          <div class="brand-icon">
            <svg viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
              <rect width="40" height="40" rx="10" fill="url(#brandGrad)"/>
              <path d="M12 16h16M12 22h12M12 28h8" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>
              <circle cx="30" cy="24" r="5" fill="#fff" opacity="0.9"/>
              <path d="M28 24h4M30 22v4" stroke="#FF9500" stroke-width="1.5" stroke-linecap="round"/>
              <defs>
                <linearGradient id="brandGrad" x1="0" y1="0" x2="40" y2="40">
                  <stop stop-color="#FFB800"/>
                  <stop offset="1" stop-color="#FF6B35"/>
                </linearGradient>
              </defs>
            </svg>
          </div>
          <span class="brand-text">校园二手</span>
        </router-link>

        <nav class="nav-links">
          <router-link to="/" class="nav-link" :class="{ active: $route.path === '/' }">
            <el-icon><HomeFilled /></el-icon>
            <span>首页</span>
          </router-link>
          <router-link v-if="isLoggedIn" to="/publish" class="nav-link publish-btn" :class="{ active: $route.path === '/publish' }">
            <el-icon><Plus /></el-icon>
            <span>发布</span>
          </router-link>
        </nav>
      </div>

      <!-- 中间搜索区 -->
      <div class="nav-search" v-if="$route.path === '/'">
        <el-icon class="search-icon-inner"><Search /></el-icon>
        <input
          v-model="searchKeyword"
          type="text"
          placeholder="搜一搜你想要的宝贝..."
          class="search-input-inner"
          @keyup.enter="doSearch"
        />
      </div>

      <!-- 右侧用户区 -->
      <div class="nav-right">
        <template v-if="!isLoggedIn">
          <router-link to="/login" class="nav-link text-link">登录</router-link>
          <router-link to="/register" class="btn-register">注册</router-link>
        </template>
        <template v-else>
          <!-- 用户下拉 -->
          <el-dropdown trigger="hover" @command="handleCommand" popper-class="user-dropdown-popper">
            <div class="user-trigger">
              <el-avatar :size="34" :src="user.avatar" class="user-avatar">
                <el-icon :size="18"><UserFilled /></el-icon>
              </el-avatar>
              <span class="user-name">{{ user.username }}</span>
              <el-icon class="arrow-icon"><ArrowDown /></el-icon>
            </div>
            <template #dropdown>
              <el-dropdown-menu>
                <el-dropdown-item command="/profile">
                  <el-icon><User /></el-icon>
                  <span>个人信息</span>
                </el-dropdown-item>
                <el-dropdown-item command="/my-goods">
                  <el-icon><Goods /></el-icon>
                  <span>我的发布</span>
                </el-dropdown-item>
                <el-dropdown-item command="/my-orders">
                  <el-icon><Document /></el-icon>
                  <span>我的订单</span>
                </el-dropdown-item>
                <el-dropdown-item command="/my-favorites">
                  <el-icon><Star /></el-icon>
                  <span>我的收藏</span>
                </el-dropdown-item>
                <el-dropdown-item v-if="user.role === 'ADMIN'" command="/admin" divided>
                  <el-icon><Setting /></el-icon>
                  <span>管理后台</span>
                </el-dropdown-item>
                <el-dropdown-item command="logout" divided>
                  <el-icon><SwitchButton /></el-icon>
                  <span style="color: #FF4757;">退出登录</span>
                </el-dropdown-item>
              </el-dropdown-menu>
            </template>
          </el-dropdown>
        </template>
      </div>
    </div>
  </header>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import {
  Search, Plus, HomeFilled, User, UserFilled, Setting,
  Star, Goods, Document, SwitchButton, ArrowDown
} from '@element-plus/icons-vue'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const route = useRoute()

const authStore = useAuthStore()
const scrolled = ref(false)
const searchKeyword = ref('')
const isLoggedIn = authStore.isLoggedIn
const user = authStore.user

function handleScroll() {
  scrolled.value = window.scrollY > 10
}

onMounted(() => window.addEventListener('scroll', handleScroll))
onUnmounted(() => window.removeEventListener('scroll', handleScroll))

function handleCommand(cmd) {
  if (cmd === 'logout') {
    authStore.clearAuth()
    window.location.href = '/login'
    return
  }
  router.push(cmd)
}

function doSearch() {
  const kw = searchKeyword.value.trim()
  if (kw) {
    router.push({ path: '/', query: { keyword: kw } })
  }
}
</script>

<style scoped>
/* ===== 导航栏容器 ===== */
.navbar {
  position: sticky;
  top: 0;
  z-index: 1000;
  background: #fff;
  transition: box-shadow var(--transition-normal);
  border-bottom: 1px solid transparent;
}

.navbar-scrolled {
  box-shadow: 0 2px 16px rgba(0, 0, 0, 0.08);
  border-bottom-color: var(--color-border);
}

.navbar-inner {
  max-width: 1240px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 60px;
  padding: 0 20px;
  gap: 20px;
}

/* ===== 左侧品牌 ===== */
.nav-left {
  display: flex;
  align-items: center;
  gap: 28px;
  flex-shrink: 0;
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  text-decoration: none;
}

.brand-icon svg {
  display: block;
  width: 36px;
  height: 36px;
}

.brand-text {
  font-size: 20px;
  font-weight: 800;
  background: linear-gradient(135deg, #FF9500, #FF6B35);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  letter-spacing: 1px;
}

.nav-links {
  display: flex;
  align-items: center;
  gap: 4px;
}

.nav-link {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 7px 16px;
  border-radius: 20px;
  font-size: var(--font-size-md);
  font-weight: 500;
  color: var(--color-text-regular);
  transition: all var(--transition-fast);
  text-decoration: none;
}

.nav-link:hover {
  background: var(--color-primary-lighter);
  color: var(--color-primary);
}

.nav-link.active {
  background: var(--color-primary-lighter);
  color: var(--color-primary);
  font-weight: 600;
}

.publish-btn {
  background: linear-gradient(135deg, #FF9500, #FF6B35);
  color: #fff !important;
  padding: 7px 18px;
  box-shadow: 0 2px 8px rgba(255, 149, 0, 0.3);
}

.publish-btn:hover {
  background: linear-gradient(135deg, #FFB84D, #FF7F50) !important;
  box-shadow: 0 4px 16px rgba(255, 149, 0, 0.4);
  transform: translateY(-1px);
}

.publish-btn.active {
  background: linear-gradient(135deg, #E68600, #E55A2B) !important;
}

.text-link {
  color: var(--color-text-regular);
  font-size: var(--font-size-md);
}

.text-link:hover {
  color: var(--color-primary);
  background: transparent;
}

/* ===== 中间搜索 ===== */
.nav-search {
  flex: 1;
  max-width: 420px;
  display: flex;
  align-items: center;
  background: var(--color-bg);
  border-radius: 24px;
  padding: 0 18px;
  height: 40px;
  border: 2px solid transparent;
  transition: all var(--transition-normal);
}

.nav-search:focus-within {
  background: #fff;
  border-color: var(--color-primary);
  box-shadow: 0 0 0 4px rgba(255, 149, 0, 0.1);
}

.search-icon-inner {
  color: var(--color-text-placeholder);
  font-size: 18px;
  flex-shrink: 0;
}

.search-input-inner {
  flex: 1;
  border: none;
  outline: none;
  background: transparent;
  padding: 0 10px;
  font-size: var(--font-size-md);
  color: var(--color-text-primary);
}

.search-input-inner::placeholder {
  color: var(--color-text-placeholder);
}

/* ===== 右侧用户区 ===== */
.nav-right {
  display: flex;
  align-items: center;
  gap: 16px;
  flex-shrink: 0;
}

.btn-register {
  background: linear-gradient(135deg, #FF9500, #FF6B35);
  color: #fff;
  padding: 8px 22px;
  border-radius: 20px;
  font-size: var(--font-size-md);
  font-weight: 600;
  text-decoration: none;
  transition: all var(--transition-fast);
  box-shadow: 0 2px 8px rgba(255, 149, 0, 0.25);
}

.btn-register:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 16px rgba(255, 149, 0, 0.4);
}

.user-trigger {
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  padding: 4px 12px 4px 4px;
  border-radius: 24px;
  transition: all var(--transition-fast);
}

.user-trigger:hover {
  background: var(--color-bg);
}

.user-avatar {
  border: 2px solid var(--color-primary-light);
  flex-shrink: 0;
}

.user-name {
  font-size: var(--font-size-md);
  font-weight: 500;
  color: var(--color-text-primary);
  max-width: 80px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.arrow-icon {
  font-size: 12px;
  color: var(--color-text-placeholder);
  transition: transform var(--transition-fast);
}

.user-trigger:hover .arrow-icon {
  transform: rotate(180deg);
}
</style>
