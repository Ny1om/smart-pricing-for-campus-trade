<template>
  <div class="container" v-loading="loading">
    <div class="form-card">
      <div class="form-header">
        <h2>{{ isEdit ? '✏️ 编辑商品' : '📦 发布商品' }}</h2>
        <p>{{ isEdit ? '修改商品信息后保存' : '填写商品信息，让更多人看到你的宝贝' }}</p>
      </div>
      <el-form :model="form" :rules="rules" ref="formRef" label-width="80px" size="large">
        <el-form-item label="标题" prop="title">
          <el-input v-model="form.title" placeholder="请输入商品标题，建议包含品牌、型号等信息" maxlength="100" show-word-limit />
        </el-form-item>
        <el-form-item label="分类" prop="categoryId">
          <el-select v-model="form.categoryId" placeholder="选择商品分类" style="width: 100%;">
            <el-option v-for="cat in categories" :key="cat.id" :label="cat.name" :value="cat.id" />
          </el-select>
        </el-form-item>

        <!-- 成色与使用时长：定价模型的关键特征 -->
        <el-form-item label="成色">
          <el-select v-model="form.conditionRank" placeholder="选择成色" style="width: 220px;">
            <el-option v-for="c in conditionOptions" :key="c.value" :label="c.label" :value="c.value" />
          </el-select>
          <el-form-item label="已使用" class="inline-item">
            <el-input-number v-model="form.useMonths" :min="0" :max="120" :controls="false"
                             placeholder="0" style="width: 110px;" />
            <span class="unit-text">个月</span>
          </el-form-item>
          <el-checkbox v-model="form.hasAccessory" class="inline-check">配件完整</el-checkbox>
        </el-form-item>

        <!-- ★ AI 智能定价助手 -->
        <el-form-item label="智能定价">
          <PricingAssistant :form="form" @apply="onApplyPrice" />
        </el-form-item>

        <el-form-item label="售价" prop="price">
          <el-input-number v-model="form.price" :min="0" :precision="2" :controls="false" placeholder="0.00" style="width: 200px;" />
          <span class="unit-text">元</span>
        </el-form-item>
        <el-form-item label="原价">
          <el-input-number v-model="form.originalPrice" :min="0" :precision="2" :controls="false" placeholder="选填" style="width: 200px;" />
          <span class="unit-text">元</span>
          <span class="hint-text">填写原价可以让买家更直观地了解优惠力度</span>
        </el-form-item>
        <el-form-item label="商品图片">
          <el-upload
            :http-request="customUpload"
            list-type="picture-card"
            :file-list="fileList"
            :on-remove="handleRemove"
            multiple
          >
            <div class="upload-placeholder">
              <el-icon :size="24"><Plus /></el-icon>
              <span>上传图片</span>
            </div>
          </el-upload>
        </el-form-item>
        <el-form-item label="描述">
          <el-input v-model="form.description" type="textarea" :rows="6" placeholder="详细描述商品状况、使用时长、瑕疵等信息，让买家更了解你的宝贝..." />
        </el-form-item>
        <el-form-item>
          <div class="form-actions">
            <el-button type="primary" size="large" @click="handleSubmit" :loading="submitting" round class="submit-btn">
              {{ isEdit ? '💾 保存修改' : '🚀 立即发布' }}
            </el-button>
            <el-button size="large" @click="router.back" round>取消</el-button>
          </div>
        </el-form-item>
      </el-form>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Plus } from '@element-plus/icons-vue'
import { publishGoods, updateGoods, getGoodsDetail, uploadImages } from '../api/goods'
import { getCategories } from '../api/category'
import PricingAssistant from '../components/PricingAssistant.vue'

const route = useRoute()
const router = useRouter()

const isEdit = computed(() => !!route.params.id)
const formRef = ref(null)
const submitting = ref(false)
const loading = ref(false)
const categories = ref([])
const uploadedUrls = ref([])
const fileList = ref([])
const urlMap = ref({})

/** 成色选项：value 与 ML 模型的 condition_rank 对齐（0 最好） */
const conditionOptions = [
  { label: '全新', value: 0 },
  { label: '几乎全新', value: 1 },
  { label: '九成新', value: 2 },
  { label: '八成新', value: 3 },
  { label: '七成新', value: 4 },
  { label: '六成新及以下', value: 5 }
]

const form = reactive({
  title: '',
  categoryId: null,
  price: null,
  originalPrice: null,
  description: '',
  // ---- 以下是定价模型所需的额外特征 ----
  conditionRank: 2,     // 默认九成新
  useMonths: 0,
  hasAccessory: false,
  brand: ''
})

/** 采纳 AI 建议价 */
function onApplyPrice(v) {
  form.price = Number(v.toFixed(2))
  ElMessage.success(`已采用建议价 ¥${form.price}`)
}

const rules = {
  title: [{ required: true, message: '请输入标题', trigger: 'blur' }],
  categoryId: [{ required: true, message: '请选择分类', trigger: 'change' }],
  price: [{ required: true, message: '请输入价格', trigger: 'blur' }]
}

onMounted(async () => {
  try {
    categories.value = (await getCategories()) || []
  } catch { /* handled by interceptor */ }
  if (isEdit.value) {
    loading.value = true
    try {
      const goods = await getGoodsDetail(route.params.id)
      form.title = goods.title
      form.categoryId = goods.categoryId
      form.price = goods.price
      form.originalPrice = goods.originalPrice
      form.description = goods.description
      try {
        const imgs = JSON.parse(goods.images || '[]')
        uploadedUrls.value = [...imgs]
        fileList.value = imgs.map((url, i) => {
          const uid = 'existing-' + i
          urlMap.value[uid] = url
          return { uid, name: 'image-' + i, url, status: 'success' }
        })
      } catch { /* ignore parse error */ }
    } catch { /* handled by interceptor */ } finally {
      loading.value = false
    }
  }
})

async function customUpload(options) {
  // Element Plus 2.x: options.file could be native File or { raw: File, uid, ... }
  const nativeFile = options.file instanceof File ? options.file : (options.file.raw || options.file)
  if (!nativeFile || !(nativeFile instanceof File)) {
    ElMessage.error('无法读取文件，请重试')
    if (options.onError) options.onError(new Error('Invalid file'))
    return
  }
  try {
    const urls = await uploadImages([nativeFile])
    const url = urls[0]
    uploadedUrls.value.push(url)
    urlMap.value[options.file.uid || url] = url
    // Notify el-upload the upload succeeded so it shows the thumbnail
    if (options.onSuccess) options.onSuccess({ url })
  } catch (err) {
    // Error toast already shown by the API interceptor, don't duplicate
    if (options.onError) options.onError(err)
  }
}

function handleRemove(uploadFile) {
  const url = urlMap.value[uploadFile.uid] || uploadFile.url
  if (url) {
    const idx = uploadedUrls.value.indexOf(url)
    if (idx > -1) uploadedUrls.value.splice(idx, 1)
    delete urlMap.value[uploadFile.uid]
  }
}

async function handleSubmit() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return
  if (uploadedUrls.value.length === 0) {
    ElMessage.warning('请至少上传一张商品图片')
    return
  }
  submitting.value = true
  try {
    const data = {
      title: form.title,
      categoryId: form.categoryId,
      price: form.price,
      originalPrice: form.originalPrice || null,
      description: form.description || '',
      images: JSON.stringify(uploadedUrls.value)
    }
    if (isEdit.value) {
      await updateGoods(route.params.id, data)
      ElMessage.success('✅ 保存成功')
    } else {
      await publishGoods(data)
      ElMessage.success('🎉 发布成功')
    }
    router.push('/my-goods')
  } catch {
    /* handled by interceptor */
  } finally {
    submitting.value = false
  }
}
</script>

<style scoped>
.form-card {
  max-width: 720px;
  margin: 0 auto;
  background: #fff;
  padding: 36px;
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-sm);
}

.form-header {
  margin-bottom: 32px;
  text-align: center;
}

.form-header h2 {
  font-size: 24px;
  font-weight: 700;
  color: var(--color-text-primary);
  margin-bottom: 8px;
}

.form-header p {
  font-size: 14px;
  color: var(--color-text-secondary);
}

.unit-text {
  margin-left: 10px;
  color: var(--color-text-secondary);
  font-size: 14px;
}

.hint-text {
  margin-left: 12px;
  color: var(--color-text-placeholder);
  font-size: 12px;
}

.upload-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  color: var(--color-text-secondary);
  font-size: 13px;
}

.form-actions {
  display: flex;
  gap: 12px;
}

/* 成色/使用时长 同行布局 */
.inline-item {
  display: inline-flex;
  margin-left: 18px;
  margin-bottom: 0;
}

.inline-check {
  margin-left: 18px;
}

/* 智能定价区域需要占满整行 */
:deep(.el-form-item__content) {
  flex-wrap: wrap;
}

:deep(.pricing-assistant) {
  width: 100%;
}

.submit-btn {
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  font-weight: 600;
  box-shadow: 0 4px 12px rgba(255, 149, 0, 0.25);
}

.submit-btn:hover {
  box-shadow: 0 6px 20px rgba(255, 149, 0, 0.4);
}
</style>
