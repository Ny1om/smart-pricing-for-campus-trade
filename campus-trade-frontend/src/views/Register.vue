<template>
  <div class="auth-page">
    <!-- 左侧品牌展示区（与登录页一致） -->
    <div class="auth-brand">
      <div class="brand-content">
        <div class="brand-logo">
          <svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="80" height="80" rx="20" fill="url(#regBrand)"/>
            <path d="M22 32h36M22 42h24M22 52h16" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
            <circle cx="62" cy="46" r="9" fill="#fff" opacity="0.9"/>
            <path d="M58 46h8M62 42v8" stroke="#FF9500" stroke-width="2" stroke-linecap="round"/>
            <defs>
              <linearGradient id="regBrand" x1="0" y1="0" x2="80" y2="80">
                <stop stop-color="#FFB800"/>
                <stop offset="1" stop-color="#FF4757"/>
              </linearGradient>
            </defs>
          </svg>
        </div>
        <h1 class="brand-title">校园二手交易</h1>
        <p class="brand-desc">加入我们，开启你的二手好物之旅<br/>发布闲置，发现惊喜</p>
        <div class="brand-features">
          <div class="feature-item">
            <span class="feature-icon">🎓</span>
            <span>学号认证</span>
          </div>
          <div class="feature-item">
            <span class="feature-icon">💬</span>
            <span>校内交易</span>
          </div>
          <div class="feature-item">
            <span class="feature-icon">⭐</span>
            <span>信用积累</span>
          </div>
        </div>
      </div>
      <div class="brand-bg-shapes">
        <div class="shape shape-1"></div>
        <div class="shape shape-2"></div>
        <div class="shape shape-3"></div>
      </div>
    </div>

    <!-- 右侧注册表单 -->
    <div class="auth-form-wrapper">
      <div class="auth-form-card">
        <div class="form-header">
          <h2>✨ 创建账号</h2>
          <p>注册后即可发布和购买二手商品</p>
        </div>
        <el-alert
          v-if="registerError"
          :title="registerError"
          type="error"
          show-icon
          :closable="false"
          style="margin-bottom: 20px;"
        />
        <el-form :model="form" :rules="rules" ref="formRef" label-width="0" size="large">
          <el-form-item prop="studentId">
            <el-input
              v-model="form.studentId"
              placeholder="学号"
              :prefix-icon="UserIcon"
              clearable
            />
          </el-form-item>
          <el-form-item prop="username">
            <el-input
              v-model="form.username"
              placeholder="昵称（将展示给其他用户）"
              :prefix-icon="AvatarIcon"
              maxlength="20"
              show-word-limit
            />
          </el-form-item>
          <el-form-item prop="phone">
            <el-input
              v-model="form.phone"
              placeholder="手机号（选填）"
              :prefix-icon="PhoneIcon"
              maxlength="15"
            />
          </el-form-item>
          <el-form-item prop="password">
            <el-input
              v-model="form.password"
              type="password"
              placeholder="密码（至少6位）"
              :prefix-icon="LockIcon"
              show-password
            />
          </el-form-item>
          <el-form-item prop="confirmPassword">
            <el-input
              v-model="form.confirmPassword"
              type="password"
              placeholder="确认密码"
              :prefix-icon="LockIcon"
              show-password
            />
          </el-form-item>
          <el-form-item>
            <el-button
              type="primary"
              size="large"
              @click="handleRegister"
              :loading="loading"
              class="submit-btn"
              round
            >
              {{ loading ? '注册中...' : '立即注册' }}
            </el-button>
          </el-form-item>
        </el-form>
        <div class="form-footer">
          已有账号？<router-link to="/login" class="link-primary">立即登录 →</router-link>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, shallowRef } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { User, Lock, UserFilled, Phone } from '@element-plus/icons-vue'
import { register } from '../api/user'

const router = useRouter()
const formRef = ref(null)
const loading = ref(false)
const registerError = ref('')

const UserIcon = shallowRef(User)
const LockIcon = shallowRef(Lock)
const AvatarIcon = shallowRef(UserFilled)
const PhoneIcon = shallowRef(Phone)

const form = reactive({
  studentId: '',
  username: '',
  phone: '',
  password: '',
  confirmPassword: ''
})

const validateConfirm = (rule, value, callback) => {
  if (value !== form.password) {
    callback(new Error('两次密码不一致'))
  } else {
    callback()
  }
}

const rules = {
  studentId: [{ required: true, message: '请输入学号', trigger: 'blur' }],
  username: [{ required: true, message: '请输入昵称', trigger: 'blur' }],
  password: [
    { required: true, message: '请输入密码', trigger: 'blur' },
    { min: 6, message: '密码至少6位', trigger: 'blur' }
  ],
  confirmPassword: [
    { required: true, message: '请确认密码', trigger: 'blur' },
    { validator: validateConfirm, trigger: 'blur' }
  ]
}

async function handleRegister() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return
  loading.value = true
  registerError.value = ''
  try {
    await register({
      studentId: form.studentId,
      username: form.username,
      password: form.password,
      phone: form.phone
    })
    ElMessage.success('🎉 注册成功，请登录')
    router.push('/login')
  } catch (err) {
    if (err.response?.data?.message) {
      registerError.value = err.response.data.message
    } else if (err.message) {
      registerError.value = err.message
    } else {
      registerError.value = '注册失败，请检查网络连接'
    }
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
/* 复用 Login 页面的完全一致样式 */
.auth-page {
  display: flex;
  min-height: calc(100vh - 60px);
}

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

.brand-bg-shapes .shape {
  position: absolute;
  border-radius: 50%;
  background: rgba(255, 149, 0, 0.08);
}

.shape-1 { width: 300px; height: 300px; top: -80px; right: -80px; }
.shape-2 { width: 200px; height: 200px; bottom: -40px; left: -40px; }
.shape-3 { width: 150px; height: 150px; top: 40%; left: 60%; }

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
  max-width: 420px;
}

.form-header {
  text-align: center;
  margin-bottom: 28px;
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
