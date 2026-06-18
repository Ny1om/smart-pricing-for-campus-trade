<template>
  <div class="container" v-loading="loading">
    <div class="page-header">
      <h2 class="page-title">我的发布</h2>
      <el-button type="primary" @click="$router.push('/publish')" round class="publish-btn">
        <el-icon><Plus /></el-icon> 发布商品
      </el-button>
    </div>

    <div v-if="!loading && goodsList.length === 0" class="empty-state">
      <el-icon :size="56"><FolderDelete /></el-icon>
      <span>还没有发布过商品</span>
      <el-button type="primary" @click="$router.push('/publish')" round>去发布第一个</el-button>
    </div>

    <div class="card-grid" v-if="goodsList.length > 0">
      <div v-for="item in goodsList" :key="item.id" class="my-goods-card">
        <div class="card-img-box" @click="$router.push(`/goods/${item.id}`)">
          <img v-if="!imgErrors[item.id]" :src="firstImage(item.images)" @error="imgError(item)" />
          <div v-else class="img-fallback">
            <el-icon :size="40" color="#dcdfe6"><PictureFilled /></el-icon>
          </div>
          <div v-if="item.status !== 'ON_SALE'" class="status-tag" :class="'tag-' + item.status.toLowerCase()">
            {{ item.status === 'SOLD' ? '已售出' : '已下架' }}
          </div>
          <!-- 价格浮标 -->
          <div class="price-float">
            <span class="price-sym">¥</span><span class="price-val">{{ item.price }}</span>
          </div>
        </div>
        <div class="card-body">
          <h3 class="card-title" @click="$router.push(`/goods/${item.id}`)">{{ item.title }}</h3>
          <div class="card-meta">
            <span><el-icon :size="14"><View /></el-icon> {{ item.viewCount || 0 }}</span>
            <span>{{ formatDate(item.createdAt) }}</span>
          </div>
        </div>
        <div class="card-actions">
          <el-button size="small" @click="$router.push(`/publish/${item.id}`)" round>
            <el-icon><Edit /></el-icon> 编辑
          </el-button>
          <el-button
            v-if="item.status !== 'OFF_SHELF'"
            size="small" type="danger" @click="handleDelete(item)" round plain>
            <el-icon><Delete /></el-icon> 删除
          </el-button>
          <el-button
            v-else
            size="small" type="danger" @click="handleDelete(item)" round>
            <el-icon><Delete /></el-icon> 彻底删除
          </el-button>
        </div>
      </div>
    </div>

    <div class="pagination" v-if="total > pageSize">
      <el-pagination
        v-model:current-page="page"
        :page-size="pageSize"
        :total="total"
        layout="prev, pager, next"
        @current-change="loadData"
        background
      />
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, PictureFilled, View, Edit, Delete } from '@element-plus/icons-vue'
import { getMyGoods, deleteGoods } from '../api/goods'

const goodsList = ref([])
const page = ref(1)
const pageSize = 12
const total = ref(0)
const loading = ref(false)
const imgErrors = ref({})

function firstImage(images) {
  try {
    const imgs = JSON.parse(images || '[]')
    return imgs[0] || ''
  } catch { return '' }
}

function imgError(item) {
  imgErrors.value[item.id] = true
}

function formatDate(d) {
  if (!d) return ''
  return d.substring(0, 10)
}

async function loadData() {
  loading.value = true
  try {
    const result = await getMyGoods(page.value, pageSize)
    goodsList.value = result.records || []
    total.value = result.total || 0
  } catch {/* handled */} finally {
    loading.value = false
  }
}

async function handleDelete(item) {
  const isOffShelf = item.status === 'OFF_SHELF'
  const message = isOffShelf
    ? `彻底删除「${item.title}」？此操作将永久删除该商品及其所有关联的订单、评价和收藏数据，完全不可恢复！`
    : `确认下架「${item.title}」？下架后商品将不再对外展示，可在列表中再次彻底删除。`
  const title = isOffShelf ? '彻底删除警告' : '下架提示'
  const confirmText = isOffShelf ? '确认彻底删除' : '确认下架'
  const type = isOffShelf ? 'error' : 'warning'

  const res = await ElMessageBox.confirm(message, title, {
    confirmButtonText: confirmText,
    cancelButtonText: '取消',
    type,
  }).catch(() => false)
  if (!res) return
  try {
    await deleteGoods(item.id)
    ElMessage.success(isOffShelf ? '已彻底删除' : '已下架')
    loadData()
  } catch {/* handled */}
}

onMounted(loadData)
</script>

<style scoped>
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 24px;
}

.page-header .page-title {
  margin-bottom: 0;
}

.publish-btn {
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  font-weight: 600;
  box-shadow: 0 2px 10px rgba(255, 149, 0, 0.25);
}

.publish-btn:hover {
  box-shadow: 0 4px 18px rgba(255, 149, 0, 0.4);
  transform: translateY(-1px);
}

.my-goods-card {
  background: #fff;
  border-radius: var(--radius-md);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
  transition: all var(--transition-normal);
}

.my-goods-card:hover {
  box-shadow: var(--shadow-md);
  transform: translateY(-2px);
}

.card-img-box {
  position: relative;
  height: 200px;
  cursor: pointer;
  overflow: hidden;
  background: #f5f5f5;
}

.card-img-box img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.4s ease;
}

.my-goods-card:hover .card-img-box img {
  transform: scale(1.05);
}

.img-fallback {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
}

.status-tag {
  position: absolute;
  top: 10px;
  left: 10px;
  padding: 3px 10px;
  border-radius: 12px;
  font-size: 11px;
  font-weight: 600;
  color: #fff;
  backdrop-filter: blur(8px);
}

.tag-sold { background: rgba(255, 71, 87, 0.85); }
.tag-off_shelf { background: rgba(139, 143, 163, 0.85); }

.price-float {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  padding: 20px 14px 10px;
  background: linear-gradient(transparent, rgba(0,0,0,0.5));
  color: #fff;
}

.price-sym { font-size: 12px; opacity: 0.9; }
.price-val { font-size: 20px; font-weight: 800; margin-left: 2px; }

.card-body {
  padding: 12px 14px;
}

.card-title {
  font-size: 15px;
  font-weight: 500;
  cursor: pointer;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 8px;
}

.card-title:hover {
  color: var(--color-primary);
}

.card-meta {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--color-text-placeholder);
}

.card-meta span {
  display: flex;
  align-items: center;
  gap: 4px;
}

.card-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  padding: 10px 14px 14px;
}
</style>
