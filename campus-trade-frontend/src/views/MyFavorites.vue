<template>
  <div class="container">
    <h2 class="page-title">❤️ 我的收藏</h2>

    <div v-loading="loading">
      <div v-if="favorites.length === 0 && !loading" class="empty-state">
        <el-icon :size="56"><Star /></el-icon>
        <span>还没有收藏过商品</span>
        <p class="empty-hint">去首页逛逛，遇到喜欢的就收藏起来吧~</p>
        <el-button type="primary" @click="$router.push('/')" round>去逛逛</el-button>
      </div>

      <div class="card-grid" v-if="favorites.length > 0">
        <div v-for="item in favorites" :key="item.id" class="fav-card" @click="$router.push(`/goods/${item.goodsId}`)">
          <div class="fav-img-wrapper">
            <img v-if="firstImage(item.images)" :src="firstImage(item.images)" />
            <div v-else class="fav-img-fallback">
              <el-icon :size="40" color="#dcdfe6"><PictureFilled /></el-icon>
            </div>
            <div v-if="item.status !== 'ON_SALE'" class="status-tag" :class="'tag-' + item.status.toLowerCase()">
              {{ item.status === 'SOLD' ? '已售出' : '已下架' }}
            </div>
            <div class="price-tag">¥{{ item.price }}</div>
          </div>
          <div class="fav-body">
            <h3 class="fav-title" :title="item.title">{{ item.title }}</h3>
            <div class="fav-seller">
              <el-icon :size="14"><User /></el-icon>
              <span>{{ item.sellerName }}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { Star, PictureFilled, User } from '@element-plus/icons-vue'
import { getMyFavorites } from '../api/favorite'

const favorites = ref([])
const loading = ref(false)

function firstImage(images) {
  try {
    const imgs = JSON.parse(images || '[]')
    return imgs[0] || ''
  } catch { return '' }
}

onMounted(async () => {
  loading.value = true
  try {
    favorites.value = (await getMyFavorites()) || []
  } catch {
    // error handled by interceptor
  } finally {
    loading.value = false
  }
})
</script>

<style scoped>
.empty-hint {
  font-size: 13px;
  color: var(--color-text-placeholder);
  margin-bottom: 8px;
}

.fav-card {
  background: #fff;
  border-radius: var(--radius-md);
  overflow: hidden;
  cursor: pointer;
  transition: all var(--transition-slow);
  box-shadow: var(--shadow-sm);
}

.fav-card:hover {
  transform: translateY(-6px);
  box-shadow: var(--shadow-hover);
}

.fav-card:hover .fav-img-wrapper img {
  transform: scale(1.08);
}

.fav-img-wrapper {
  position: relative;
  height: 200px;
  overflow: hidden;
  background: #f5f5f5;
}

.fav-img-wrapper img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.4s ease;
}

.fav-img-fallback {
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

.price-tag {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  padding: 20px 14px 10px;
  background: linear-gradient(transparent, rgba(0,0,0,0.5));
  color: #fff;
  font-size: 20px;
  font-weight: 800;
}

.fav-body {
  padding: 12px 14px 14px;
}

.fav-title {
  font-size: 15px;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 8px;
  color: var(--color-text-primary);
}

.fav-seller {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  color: var(--color-text-secondary);
}
</style>
