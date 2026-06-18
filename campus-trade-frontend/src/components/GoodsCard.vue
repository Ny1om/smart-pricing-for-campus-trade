<template>
  <div class="goods-card" @click="goDetail">
    <!-- 图片区域 -->
    <div class="card-img-wrapper">
      <img
        v-if="firstImage && !imgFailed"
        :src="firstImage"
        alt="商品图片"
        class="card-img"
        @error="onImgError"
      />
      <div v-else class="card-img-placeholder">
        <el-icon :size="48" color="#dcdfe6"><PictureFilled /></el-icon>
      </div>
      <!-- 状态标签 -->
      <div v-if="statusBadge" class="status-badge" :class="'badge-' + statusBadge.type">
        {{ statusBadge.text }}
      </div>
      <!-- 价格浮标 -->
      <div class="price-float">
        <span class="price-symbol">¥</span>
        <span class="price-value">{{ goods.price }}</span>
      </div>
    </div>
    <!-- 信息区域 -->
    <div class="card-body">
      <h3 class="card-title" :title="goods.title">{{ goods.title }}</h3>
      <div class="card-footer">
        <div class="card-seller" v-if="goods.sellerName">
          <el-avatar :size="20" :src="goods.sellerAvatar" class="seller-avatar" />
          <span class="seller-name">{{ goods.sellerName }}</span>
        </div>
        <div class="card-meta">
          <el-icon :size="14"><View /></el-icon>
          <span>{{ goods.viewCount || 0 }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { useRouter } from 'vue-router'
import { PictureFilled, View } from '@element-plus/icons-vue'

const props = defineProps({
  goods: { type: Object, required: true }
})

const router = useRouter()
const imgFailed = ref(false)

const firstImage = computed(() => {
  if (imgFailed.value) return ''
  try {
    const imgs = JSON.parse(props.goods.images || '[]')
    return imgs[0] || ''
  } catch {
    return ''
  }
})

const statusBadge = computed(() => {
  const s = props.goods.status
  if (s === 'SOLD') return { text: '已售出', type: 'sold' }
  if (s === 'OFF_SHELF') return { text: '已下架', type: 'off' }
  return null
})

function onImgError() {
  imgFailed.value = true
}

function goDetail() {
  router.push(`/goods/${props.goods.id}`)
}
</script>

<style scoped>
.goods-card {
  background: #fff;
  border-radius: var(--radius-md);
  overflow: hidden;
  cursor: pointer;
  transition: all var(--transition-slow);
  box-shadow: var(--shadow-sm);
}

.goods-card:hover {
  transform: translateY(-6px);
  box-shadow: var(--shadow-hover);
}

.goods-card:hover .card-img {
  transform: scale(1.08);
}

/* ===== 图片区域 ===== */
.card-img-wrapper {
  position: relative;
  width: 100%;
  height: 210px;
  overflow: hidden;
  background: #f5f5f5;
}

.card-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1);
}

.card-img-placeholder {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #f5f5f5, #e8e8e8);
}

/* ===== 状态标签 ===== */
.status-badge {
  position: absolute;
  top: 10px;
  left: 10px;
  padding: 4px 10px;
  border-radius: 12px;
  font-size: 11px;
  font-weight: 600;
  color: #fff;
  backdrop-filter: blur(8px);
  letter-spacing: 1px;
}

.badge-sold {
  background: rgba(255, 71, 87, 0.85);
}

.badge-off {
  background: rgba(139, 143, 163, 0.85);
}

/* ===== 价格浮标 ===== */
.price-float {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  padding: 20px 14px 10px;
  background: linear-gradient(transparent, rgba(0, 0, 0, 0.55));
  color: #fff;
  display: flex;
  align-items: baseline;
  gap: 2px;
}

.price-symbol {
  font-size: 13px;
  font-weight: 600;
  opacity: 0.9;
}

.price-value {
  font-size: 22px;
  font-weight: 800;
  letter-spacing: 0.5px;
}

/* ===== 信息区域 ===== */
.card-body {
  padding: 12px 14px 14px;
}

.card-title {
  font-size: 15px;
  font-weight: 500;
  color: var(--color-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 12px;
  line-height: 1.4;
}

.card-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.card-seller {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: 1;
  min-width: 0;
}

.seller-avatar {
  flex-shrink: 0;
  border: 1.5px solid var(--color-border);
}

.seller-name {
  font-size: 12px;
  color: var(--color-text-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.card-meta {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  color: var(--color-text-placeholder);
  flex-shrink: 0;
}
</style>
