<template>
  <div class="container">
    <!-- 加载中 -->
    <div v-if="loading" class="profile-loading">
      <div class="profile-card">
        <h2 class="page-title">👤 个人信息</h2>
        <div class="profile-content">
          <div class="profile-sidebar">
            <el-skeleton>
              <template #template>
                <el-skeleton-item variant="circle" style="width:110px;height:110px;" />
                <div style="margin-top:16px;text-align:center;">
                  <el-skeleton-item variant="text" style="width:80px;height:20px;margin:0 auto;" />
                </div>
              </template>
            </el-skeleton>
          </div>
          <div class="profile-form-section">
            <el-skeleton :rows="4" />
          </div>
        </div>
      </div>
    </div>

    <!-- 加载失败 -->
    <div v-else-if="loadError" class="profile-error">
      <div class="profile-card">
        <h2 class="page-title">👤 个人信息</h2>
        <div class="error-state">
          <el-icon :size="56" color="#dcdfe6"><WarningFilled /></el-icon>
          <p class="error-main-text">{{ errorMessage }}</p>
          <p class="error-hint-text" v-if="errorMessage.includes('后端服务')">请先运行 启动后端.bat 启动后端服务</p>
          <el-button type="primary" @click="loadProfile" round>重新加载</el-button>
        </div>
      </div>
    </div>

    <!-- 正常显示 -->
    <div class="profile-card" v-else-if="profile">
      <h2 class="page-title">👤 个人信息</h2>

      <div class="profile-content">
        <!-- 左侧：头像 + 信用分 -->
        <div class="profile-sidebar">
          <div class="avatar-section">
            <div class="avatar-ring">
              <el-avatar :size="110" :src="profile.avatar" class="profile-avatar">
                <el-icon :size="48"><UserFilled /></el-icon>
              </el-avatar>
            </div>
            <el-upload
              :http-request="handleAvatarUpload"
              :show-file-list="false"
              accept="image/*"
            >
              <el-button size="small" round class="change-avatar-btn">
                <el-icon><Camera /></el-icon> 更换头像
              </el-button>
            </el-upload>
          </div>
          <div class="credit-section">
            <div class="credit-card">
              <div class="credit-ring-wrapper">
                <el-progress type="circle" :percentage="creditPercent" :color="creditColor" :width="90" :stroke-width="8">
                  <span class="credit-value">{{ profile.creditScore }}</span>
                </el-progress>
              </div>
              <div class="credit-label">信用分</div>
              <div class="credit-level">{{ creditLevel }}</div>
            </div>
          </div>
        </div>

        <!-- 右侧：表单 -->
        <div class="profile-form-section">
          <el-form :model="editForm" label-width="70px" class="profile-form" size="large">
            <el-form-item label="学号">
              <el-input :model-value="profile.studentId" disabled />
            </el-form-item>
            <el-form-item label="昵称">
              <el-input v-model="editForm.username" maxlength="20" placeholder="给自己起个名字" />
            </el-form-item>
            <el-form-item label="手机号">
              <el-input v-model="editForm.phone" maxlength="15" placeholder="选填" />
            </el-form-item>
            <el-form-item label="新密码">
              <el-input v-model="editForm.password" type="password" show-password placeholder="不修改请留空" />
            </el-form-item>
            <el-form-item>
              <el-button type="primary" size="large" @click="handleSave" :loading="saving" round class="save-btn">
                💾 保存修改
              </el-button>
            </el-form-item>
          </el-form>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { UserFilled, Camera, WarningFilled } from '@element-plus/icons-vue'
import { getProfile, updateProfile, uploadAvatar } from '../api/user'
import { useAuthStore } from '../stores/auth'

const authStore = useAuthStore()

const profile = ref(null)
const saving = ref(false)
const loading = ref(false)
const loadError = ref(false)
const errorMessage = ref('')

const editForm = reactive({
  username: '',
  phone: '',
  password: ''
})

const creditPercent = computed(() => {
  if (!profile.value) return 0
  return Math.min(100, Math.round(profile.value.creditScore / 5 * 100))
})

const creditColor = computed(() => {
  const s = profile.value?.creditScore || 0
  if (s >= 80) return '#2ED573'
  if (s >= 60) return '#FFA502'
  return '#FF4757'
})

const creditLevel = computed(() => {
  const s = profile.value?.creditScore || 0
  if (s >= 90) return '🏆 信用极好'
  if (s >= 80) return '👍 信用优秀'
  if (s >= 60) return '👌 信用良好'
  return '📝 信用积累中'
})

async function loadProfile() {
  loading.value = true
  loadError.value = false
  errorMessage.value = ''
  try {
    profile.value = await getProfile()
    editForm.username = profile.value.username
    editForm.phone = profile.value.phone
  } catch (err) {
    loadError.value = true
    // Extract a useful error message
    if (err.response?.status === 401) {
      errorMessage.value = '登录已过期，请重新登录'
      authStore.clearAuth()
      setTimeout(() => { window.location.href = '/login' }, 1500)
    } else if (err.response?.data?.message) {
      errorMessage.value = err.response.data.message
    } else if (err.message) {
      errorMessage.value = err.message
    } else {
      errorMessage.value = '加载失败，请检查后端服务是否启动'
    }
  } finally {
    loading.value = false
  }
}

async function handleSave() {
  saving.value = true
  try {
    await updateProfile({
      username: editForm.username,
      phone: editForm.phone,
      password: editForm.password || undefined
    })
    ElMessage.success('保存成功 ✅')
    authStore.updateUser({ username: editForm.username, avatar: profile.value.avatar })
  } catch {/* handled */} finally {
    saving.value = false
  }
}

async function handleAvatarUpload(options) {
  // Element Plus 2.x: options.file could be native File or { raw: File, uid, ... }
  const nativeFile = options.file instanceof File ? options.file : (options.file.raw || options.file)
  if (!nativeFile || !(nativeFile instanceof File)) {
    ElMessage.error('无法读取头像文件，请重试')
    if (options.onError) options.onError(new Error('Invalid file'))
    return
  }
  try {
    const url = await uploadAvatar(nativeFile)
    profile.value.avatar = url
    authStore.updateUser({ avatar: url })
    ElMessage.success('头像更新成功！')
    if (options.onSuccess) options.onSuccess({ url })
  } catch (err) {
    // Error toast already shown by API interceptor
    if (options.onError) options.onError(err)
  }
}

onMounted(loadProfile)
</script>

<style scoped>
.profile-card {
  max-width: 760px;
  margin: 0 auto;
  background: #fff;
  padding: 36px;
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-sm);
}

.profile-content {
  display: flex;
  gap: 48px;
  margin-top: 28px;
}

.profile-sidebar {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 28px;
  min-width: 160px;
}

.avatar-section {
  text-align: center;
}

.avatar-ring {
  padding: 4px;
  border-radius: 50%;
  background: linear-gradient(135deg, #FFB800, #FF6B35);
  margin-bottom: 12px;
  display: inline-block;
}

.profile-avatar {
  border: 3px solid #fff;
}

.change-avatar-btn {
  margin-top: 4px;
}

.credit-section {
  text-align: center;
}

.credit-card {
  background: var(--color-bg);
  padding: 20px;
  border-radius: var(--radius-md);
}

.credit-value {
  font-size: 28px;
  font-weight: 800;
  color: var(--color-text-primary);
}

.credit-label {
  margin-top: 8px;
  font-size: 13px;
  color: var(--color-text-secondary);
}

.credit-level {
  margin-top: 4px;
  font-size: 13px;
  font-weight: 600;
  color: var(--color-primary);
}

.profile-form-section {
  flex: 1;
}

.save-btn {
  width: 100%;
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  font-weight: 600;
  height: 46px;
  box-shadow: 0 4px 12px rgba(255, 149, 0, 0.25);
}

.save-btn:hover {
  box-shadow: 0 6px 20px rgba(255, 149, 0, 0.4);
}

/* 加载和错误状态 */
.profile-loading .profile-card,
.profile-error .profile-card {
  max-width: 760px;
  margin: 0 auto;
  background: #fff;
  padding: 36px;
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-sm);
}

.error-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  padding: 40px 20px;
  color: var(--color-text-secondary);
  font-size: 15px;
}

.error-main-text {
  font-size: 15px;
  color: var(--color-text-regular);
  font-weight: 500;
}

.error-hint-text {
  font-size: 13px;
  color: var(--color-text-placeholder);
}
</style>
