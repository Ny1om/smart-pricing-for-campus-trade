<template>
  <div class="auth-page">
    <!-- 左侧品牌展示区 -->
    <div class="auth-brand">
      <div class="brand-content">
        <div class="brand-logo">
          <svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="80" height="80" rx="20" fill="url(#loginBrand)"/>
            <path d="M22 32h36M22 42h24M22 52h16" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
            <circle cx="62" cy="46" r="9" fill="#fff" opacity="0.9"/>
            <path d="M58 46h8M62 42v8" stroke="#FF9500" stroke-width="2" stroke-linecap="round"/>
            <defs>
              <linearGradient id="loginBrand" x1="0" y1="0" x2="80" y2="80">
                <stop stop-color="#FFB800"/>
                <stop offset="1" stop-color="#FF4757"/>
              </linearGradient>
            </defs>
          </svg>
        </div>
        <h1 class="brand-title">校园二手交易</h1>
        <p class="brand-desc">让闲置流转，让好物相遇<br/>安全 · 便捷 · 值得信赖</p>
        <div class="brand-features">
          <div class="feature-item">
            <span class="feature-icon">🔒</span>
            <span>实名认证</span>
          </div>
          <div class="feature-item">
            <span class="feature-icon">⚡</span>
            <span>快速交易</span>
          </div>
          <div class="feature-item">
            <span class="feature-icon">🤝</span>
            <span>信用保障</span>
          </div>
        </div>
      </div>
      <!-- 装饰背景 -->
      <div class="brand-bg-shapes">
        <div class="shape shape-1"></div>
        <div class="shape shape-2"></div>
        <div class="shape shape-3"></div>
      </div>
    </div>

    <!-- 右侧登录表单 -->
    <div class="auth-form-wrapper">
      <div class="auth-form-card">
        <div class="form-header">
          <h2>👋 欢迎回来</h2>
          <p>登录你的账号，继续交易之旅</p>
        </div>
        <el-alert
          v-if="loginError"
          :title="loginError"
          type="error"
          show-icon
          :closable="false"
          style="margin-bottom: 20px;"
        />
        <el-form :model="form" :rules="rules" ref="formRef" label-width="0" size="large">
          <el-form-item prop="studentId">
            <el-input
              v-model="form.studentId"
              placeholder="请输入学号"
              :prefix-icon="UserIcon"
              clearable
            />
          </el-form-item>
          <el-form-item prop="password">
            <el-input
              v-model="form.password"
              type="password"
              placeholder="请输入密码"
              :prefix-icon="LockIcon"
              @keyup.enter="handleLogin"
              show-password
            />
          </el-form-item>
          <el-form-item>
            <el-button
              type="primary"
              size="large"
              @click="handleLogin"
              :loading="loading"
              class="submit-btn"
              round
            >
              {{ loading ? '登录中...' : '登录' }}
            </el-button>
          </el-form-item>
        </el-form>
        <div class="form-footer">
          还没有账号？<router-link to="/register" class="link-primary">立即注册 →</router-link>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, shallowRef } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { User, Lock } from '@element-plus/icons-vue'
import { login } from '../api/user'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const authStore = useAuthStore()
const formRef = ref(null)
const loading = ref(false)
const loginError = ref('')

const UserIcon = shallowRef(User)
const LockIcon = shallowRef(Lock)

const form = reactive({
  studentId: '',
  password: ''
})

const rules = {
  studentId: [{ required: true, message: '请输入学号', trigger: 'blur' }],
  password: [{ required: true, message: '请输入密码', trigger: 'blur' }]
}

async function handleLogin() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return
  loading.value = true
  loginError.value = ''
  try {
    const data = await login(form)
    authStore.setAuth(data.token, data.user)
    ElMessage.success('登录成功，欢迎回来！')
    window.location.href = '/'
  } catch (err) {
    // Show the actual error on the form
    // Priority: API business error > server error > axios error > fallback
    if (err.response?.data?.message) {
      loginError.value = err.response.data.message
    } else if (err.response?.data?.error) {
      loginError.value = err.response.data.error
    } else if (err.displayMessage) {
      loginError.value = err.displayMessage
    } else {
      loginError.value = '登录失败，请确认后端服务已启动'
    }
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
/* ===== 布局 ===== */
.auth-page {
  display: flex;
  min-height: calc(100vh - 60px);
}

/* ===== 左侧品牌区 ===== */
.auth-brand {
  flex: 1;
  position: relative;
  background: linear-gradient(160deg, #FFF8F0 0%, #FFF0E0 30%, #FFE8D0 60%, #FFE0C0 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}

.brand-content {
  position: relative;
  z-index: 2;
  text-align: center;
  padding: 40px;
}

.brand-logo svg {
  width: 80px;
  height: 80px;
  filter: drop-shadow(0 8px 24px rgba(255, 107, 53, 0.25));
}

.brand-title {
  font-size: 28px;
  font-weight: 800;
  background: linear-gradient(135deg, #FF9500, #FF4757);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  margin: 20px 0 12px;
}

.brand-desc {
  font-size: 15px;
  color: #8B6F5E;
  line-height: 1.8;
  margin-bottom: 28px;
}

.brand-features {
  display: flex;
  gap: 20px;
  justify-content: center;
}

.feature-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: #8B6F5E;
  background: rgba(255,255,255,0.6);
  padding: 8px 16px;
  border-radius: 20px;
}

.feature-icon {
  font-size: 16px;
}

/* 装饰形状 */
.brand-bg-shapes .shape {
  position: absolute;
  border-radius: 50%;
  background: rgba(255, 149, 0, 0.08);
}

.shape-1 {
  width: 300px;
  height: 300px;
  top: -80px;
  right: -80px;
}

.shape-2 {
  width: 200px;
  height: 200px;
  bottom: -40px;
  left: -40px;
}

.shape-3 {
  width: 150px;
  height: 150px;
  top: 40%;
  left: 60%;
}

/* ===== 右侧表单区 ===== */
.auth-form-wrapper {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #fff;
  padding: 40px;
}

.auth-form-card {
  width: 100%;
  max-width: 400px;
}

.form-header {
  text-align: center;
  margin-bottom: 36px;
}

.form-header h2 {
  font-size: 26px;
  font-weight: 700;
  color: var(--color-text-primary);
  margin-bottom: 8px;
}

.form-header p {
  font-size: 14px;
  color: var(--color-text-secondary);
}

.submit-btn {
  width: 100%;
  height: 46px;
  font-size: 16px;
  font-weight: 600;
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  box-shadow: 0 4px 16px rgba(255, 149, 0, 0.3);
  transition: all var(--transition-normal);
}

.submit-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 24px rgba(255, 149, 0, 0.45) !important;
}

.form-footer {
  text-align: center;
  font-size: 14px;
  color: var(--color-text-secondary);
  padding-top: 8px;
}

.link-primary {
  color: var(--color-primary);
  font-weight: 600;
}

.link-primary:hover {
  color: var(--color-primary-dark);
}
</style>
