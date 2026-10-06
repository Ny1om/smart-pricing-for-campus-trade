<template>
  <div class="container" v-loading="loading">
    <!-- 面包屑导航 -->
    <div class="breadcrumb">
      <router-link to="/">首页</router-link>
      <span class="breadcrumb-sep">/</span>
      <router-link to="/" v-if="goods">{{ goods.categoryName || '全部' }}</router-link>
      <span class="breadcrumb-sep">/</span>
      <span class="breadcrumb-current">{{ goods?.title || '商品详情' }}</span>
    </div>

    <!-- 加载失败 -->
    <div v-if="!loading && !goods" class="detail-error">
      <div class="error-card">
        <el-icon :size="56" color="#dcdfe6"><WarningFilled /></el-icon>
        <p>加载失败，该商品可能不存在或已被删除</p>
        <el-button type="primary" @click="$router.push('/')" round>返回首页</el-button>
      </div>
    </div>

    <div class="detail-layout" v-else-if="goods">
      <!-- 左侧图片画廊 -->
      <div class="detail-gallery">
        <div class="main-image-box">
          <img v-if="mainImage" :src="mainImage" alt="商品图片" class="main-image" />
          <div v-else class="main-image-empty">
            <el-icon :size="64" color="#dcdfe6"><PictureFilled /></el-icon>
            <span>暂无图片</span>
          </div>
          <!-- 图片导航箭头 -->
          <div v-if="imageList.length > 1" class="img-nav-arrows">
            <button class="img-arrow img-arrow-left" @click="prevImage" :disabled="selectedImage === 0">
              <el-icon><ArrowLeft /></el-icon>
            </button>
            <button class="img-arrow img-arrow-right" @click="nextImage" :disabled="selectedImage === imageList.length - 1">
              <el-icon><ArrowRight /></el-icon>
            </button>
          </div>
          <!-- 图片计数 -->
          <div v-if="imageList.length > 1" class="img-counter">
            {{ selectedImage + 1 }} / {{ imageList.length }}
          </div>
        </div>
        <div class="thumb-list" v-if="imageList.length > 1">
          <div
            v-for="(img, i) in imageList"
            :key="i"
            class="thumb-item"
            :class="{ active: i === selectedImage }"
            @click="selectedImage = i"
          >
            <img :src="img" />
          </div>
        </div>
      </div>

      <!-- 右侧商品信息 -->
      <div class="detail-info">
        <!-- 状态标签 -->
        <div class="info-status" v-if="goods.status !== 'ON_SALE'">
          <el-tag :type="goods.status === 'SOLD' ? 'danger' : 'info'" size="large" round>
            {{ goods.status === 'SOLD' ? '已售出' : '已下架' }}
          </el-tag>
        </div>

        <!-- 标题 -->
        <h1 class="goods-title">{{ goods.title }}</h1>

        <!-- 价格区 -->
        <div class="price-box">
          <div class="price-main">
            <span class="price-symbol">¥</span>
            <span class="price-number">{{ goods.price }}</span>
          </div>
          <div class="price-original" v-if="goods.originalPrice">
            <span class="original-label">原价</span>
            <span class="original-value">¥{{ goods.originalPrice }}</span>
          </div>
          <div class="price-saved" v-if="goods.originalPrice && goods.originalPrice > goods.price">
            省了 ¥{{ (goods.originalPrice - goods.price).toFixed(2) }}
          </div>
        </div>

        <!-- ★ AI 定价诊断（campus-trade 3.0 新增）-->
        <div v-if="pricing && pricing.p50" class="ai-price-box">
          <div class="ai-price-header">
            <span class="ai-badge">🤖 AI 定价分析</span>
            <el-tag :type="pricing.reasonable ? 'success' : 'warning'" size="small" effect="light">
              {{ pricing.diagnosis }}
            </el-tag>
          </div>
          <div class="ai-price-range">
            模型建议价
            <b>¥{{ pricing.p50 }}</b>
            <span class="ai-price-interval">
              （合理区间 ¥{{ pricing.p25 }} ~ ¥{{ pricing.p75 }}）
            </span>
          </div>
          <div v-if="pricing.factors && pricing.factors.length" class="ai-price-factors">
            <span v-for="(f, i) in pricing.factors.slice(0, 4)" :key="i" class="ai-factor-chip">
              {{ f.feature }}：{{ f.value }}
            </span>
          </div>
        </div>

        <!-- 元信息 -->
        <div class="meta-row">
          <div class="meta-item">
            <el-icon><Folder /></el-icon>
            <span>{{ goods.categoryName || '未分类' }}</span>
          </div>
          <div class="meta-item">
            <el-icon><View /></el-icon>
            <span>{{ goods.viewCount || 0 }} 次浏览</span>
          </div>
          <div class="meta-item">
            <el-icon><Clock /></el-icon>
            <span>{{ formatDate(goods.createdAt) }}</span>
          </div>
        </div>

        <!-- 分隔线 -->
        <div class="divider"></div>

        <!-- 卖家信息 -->
        <div class="seller-card" v-if="goods.seller">
          <router-link :to="`/profile`" class="seller-link">
            <el-avatar :size="48" :src="goods.seller.avatar" class="seller-avatar">
              <el-icon :size="24"><UserFilled /></el-icon>
            </el-avatar>
            <div class="seller-detail">
              <div class="seller-name">
                {{ goods.seller.username }}
                <span class="seller-badge" v-if="goods.seller.creditScore >= 80">认证卖家</span>
              </div>
              <div class="seller-credit">
                <el-progress
                  :percentage="creditPercent"
                  :color="creditColor"
                  :stroke-width="6"
                  :show-text="false"
                  style="width: 120px;"
                />
                <span class="credit-text">信用 {{ goods.seller.creditScore }} 分</span>
              </div>
            </div>
          </router-link>
        </div>

        <!-- 操作区 -->
        <div class="action-area" v-if="isLoggedIn && goods.status === 'ON_SALE'">
          <div class="remark-input-wrapper">
            <el-input
              v-model="remark"
              placeholder="给卖家留言（选填）..."
              :rows="2"
              type="textarea"
              class="remark-input"
            />
          </div>
          <div class="action-buttons">
            <el-button
              :type="favorited ? 'warning' : 'default'"
              size="large"
              @click="toggleFavorite"
              :loading="favLoading"
              class="btn-fav"
              :class="{ favorited: favorited }"
              round
            >
              <el-icon :size="18"><StarFilled v-if="favorited" /><Star v-else /></el-icon>
              {{ favorited ? '已收藏' : '收藏' }}
            </el-button>
            <el-button
              type="primary"
              size="large"
              @click="handleBuy"
              :loading="buying"
              class="btn-buy"
              round
            >
              <el-icon><ShoppingCartFull /></el-icon>
              立即购买
            </el-button>
          </div>
        </div>
        <div v-else-if="!isLoggedIn" class="login-hint-card">
          <el-icon :size="24"><Lock /></el-icon>
          <span>请先 <router-link to="/login">登录</router-link> 后购买</span>
        </div>
      </div>
    </div>

    <!-- 商品描述 -->
    <div class="detail-section" v-if="goods">
      <div class="section-title-bar">
        <h3>📝 商品描述</h3>
      </div>
      <div class="description-content">
        {{ goods.description || '卖家很懒，什么都没写~' }}
      </div>
    </div>

    <!-- 评价区 -->
    <div class="detail-section">
      <div class="section-title-bar">
        <h3>💬 商品评价</h3>
        <span class="review-count-badge">{{ reviews.length }} 条</span>
      </div>
      <div v-if="reviews.length === 0" class="empty-state-small">
        <el-icon :size="40" color="#dcdfe6"><ChatLineSquare /></el-icon>
        <span>暂无评价，购买后可以评价哦</span>
      </div>
      <div v-else class="review-list">
        <div v-for="r in reviews" :key="r.id" class="review-item">
          <div class="review-top">
            <el-avatar :size="36" :src="r.reviewerAvatar" class="review-avatar" />
            <div class="review-meta">
              <span class="review-name">{{ r.reviewerName }}</span>
              <span class="review-date">{{ formatDate(r.createdAt) }}</span>
            </div>
            <el-rate :model-value="r.rating" disabled show-score size="small" />
          </div>
          <p class="review-body">{{ r.content }}</p>
        </div>
      </div>
    </div>

    <!-- ★ 相似商品推荐（campus-trade 3.0 新增）-->
    <div v-if="similarList.length" class="detail-section">
      <div class="section-title-bar">
        <h3>🔍 相似商品推荐</h3>
        <span class="review-count-badge">{{ similarLabel }}</span>
      </div>
      <div class="similar-grid">
        <div v-for="s in similarList" :key="s.id" class="similar-card" @click="goGoods(s.id)">
          <div class="similar-img-wrap">
            <img v-if="firstImg(s.images)" :src="firstImg(s.images)" class="similar-img" />
            <div v-else class="similar-img-placeholder">
              <el-icon :size="26" color="#dcdfe6"><PictureFilled /></el-icon>
            </div>
          </div>
          <div class="similar-body">
            <div class="similar-name" :title="s.title">{{ s.title }}</div>
            <div class="similar-price">¥{{ s.price }}</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  Star, StarFilled, PictureFilled, ArrowLeft, ArrowRight,
  Folder, View, Clock, Lock, ShoppingCartFull, ChatLineSquare, UserFilled, WarningFilled
} from '@element-plus/icons-vue'
import { getGoodsDetail } from '../api/goods'
import { priceSuggestForGoods } from '../api/ai'
import { recommendSimilar } from '../api/recommend'
import { createOrder } from '../api/order'
import { getReviewsByGoods } from '../api/review'
import { addFavorite, removeFavorite, checkFavorite } from '../api/favorite'
import { trackClick, trackExpose, flush } from '../utils/track'
import { useAuthStore } from '../stores/auth'

const route = useRoute()
const router = useRouter()

const goods = ref(null)
const reviews = ref([])
const selectedImage = ref(0)
const remark = ref('')
const buying = ref(false)
const favorited = ref(false)
const favLoading = ref(false)
const loading = ref(false)

// ---- AI 增强数据（campus-trade 3.0）----
const pricing = ref(null)
const similarList = ref([])
const similarLabel = ref('')

const isLoggedIn = useAuthStore().isLoggedIn

const imageList = computed(() => {
  try {
    return JSON.parse(goods.value?.images || '[]')
  } catch { return [] }
})

const mainImage = computed(() => imageList.value[selectedImage.value] || '')

const creditPercent = computed(() => {
  if (!goods.value?.seller) return 0
  return Math.min(100, Math.round(goods.value.seller.creditScore / 5 * 100))
})

const creditColor = computed(() => {
  const s = goods.value?.seller?.creditScore || 0
  if (s >= 80) return '#2ED573'
  if (s >= 60) return '#FFA502'
  return '#FF4757'
})

function prevImage() {
  if (selectedImage.value > 0) selectedImage.value--
}

function nextImage() {
  if (selectedImage.value < imageList.value.length - 1) selectedImage.value++
}

onMounted(async () => {
  loading.value = true
  try {
    const id = route.params.id
    goods.value = await getGoodsDetail(id)
    reviews.value = (await getReviewsByGoods(id)) || []
    if (isLoggedIn.value) {
      favorited.value = await checkFavorite(id) || false
    }
    // 埋点：进入详情页视为一次点击行为
    trackClick(id, 0, 'DETAIL')

    // 并行加载 AI 定价分析与相似商品（失败不影响主流程）
    loadAiEnhancements(id)
  } catch {
    /* handled by interceptor */
  } finally {
    loading.value = false
  }
})

/** 加载 AI 定价诊断与相似商品推荐（非阻塞） */
async function loadAiEnhancements(id) {
  try {
    pricing.value = await priceSuggestForGoods(id)
  } catch { pricing.value = null }

  try {
    const list = await recommendSimilar(id, 8)
    similarList.value = Array.isArray(list) ? list : []
    const src = similarList.value[0]?.source
    similarLabel.value = src === 'AI实时' ? 'AI 实时计算' : (src || '同品类')
    // 相似商品曝光埋点
    similarList.value.forEach((s, i) => trackExpose(s.id, i, 'SIMILAR'))
  } catch { similarList.value = [] }
}

function goGoods(id) {
  router.push(`/goods/${id}`)
}

function firstImg(images) {
  try {
    return JSON.parse(images || '[]')[0] || ''
  } catch { return '' }
}

async function toggleFavorite() {
  favLoading.value = true
  try {
    if (favorited.value) {
      await removeFavorite(goods.value.id)
      ElMessage.success('已取消收藏')
    } else {
      await addFavorite(goods.value.id)
      ElMessage.success('收藏成功 ❤️')
    }
    favorited.value = !favorited.value
  } catch {
    /* handled by interceptor */
  } finally {
    favLoading.value = false
  }
}

async function handleBuy() {
  const res = await ElMessageBox.confirm(
    `确认以 ¥${goods.value.price} 购买「${goods.value.title}」？`,
    '确认购买',
    { confirmButtonText: '确认购买', cancelButtonText: '再想想', type: 'info' }
  ).catch(() => false)
  if (!res) return
  buying.value = true
  try {
    await createOrder({ goodsId: goods.value.id, remark: remark.value })
    ElMessage.success('🎉 购买成功！请在订单中查看')
    router.push('/my-orders')
  } catch {
    /* handled by interceptor */
  } finally {
    buying.value = false
  }
}

function formatDate(dateStr) {
  if (!dateStr) return ''
  return dateStr.substring(0, 10) + ' ' + dateStr.substring(11, 16)
}
</script>

<style scoped>
/* ===== AI 定价分析 ===== */
.ai-price-box {
  background: linear-gradient(135deg, #f0f7ff 0%, #f7f2ff 100%);
  border: 1px solid #dbe7fb;
  border-radius: var(--radius-md);
  padding: 13px 15px;
  margin-top: 16px;
}

.ai-price-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 9px;
}

.ai-badge {
  font-size: 13px;
  font-weight: 600;
  color: #2b6cb0;
}

.ai-price-range {
  font-size: 13.5px;
  color: var(--color-text-secondary);
  line-height: 1.7;
}
.ai-price-range b {
  font-size: 18px;
  color: #2b6cb0;
  margin: 0 3px;
}
.ai-price-interval {
  font-size: 12px;
  color: var(--color-text-placeholder);
}

.ai-price-factors {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 9px;
}
.ai-factor-chip {
  font-size: 11.5px;
  color: #5a6b7f;
  background: rgba(255,255,255,0.8);
  border-radius: 10px;
  padding: 3px 9px;
}

/* ===== 相似商品 ===== */
.similar-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 13px;
}

.similar-card {
  background: #fff;
  border-radius: var(--radius-sm);
  overflow: hidden;
  cursor: pointer;
  transition: all var(--transition-normal);
  box-shadow: var(--shadow-sm);
}
.similar-card:hover {
  transform: translateY(-4px);
  box-shadow: var(--shadow-hover);
}

.similar-img-wrap {
  height: 110px;
  background: #f5f5f5;
  overflow: hidden;
}
.similar-img { width: 100%; height: 100%; object-fit: cover; transition: transform 0.35s; }
.similar-card:hover .similar-img { transform: scale(1.07); }
.similar-img-placeholder {
  width: 100%; height: 100%;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #f5f5f5, #e8e8e8);
}

.similar-body { padding: 8px 10px 10px; }
.similar-name {
  font-size: 12.5px;
  color: var(--color-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 5px;
}
.similar-price {
  font-size: 15px;
  font-weight: 700;
  color: #ff6b35;
}

/* ===== 面包屑 ===== */
.breadcrumb {
  padding: 12px 0;
  font-size: 13px;
  color: var(--color-text-secondary);
}

.breadcrumb a {
  color: var(--color-text-secondary);
  transition: color var(--transition-fast);
}

.breadcrumb a:hover {
  color: var(--color-primary);
}

.breadcrumb-sep {
  margin: 0 8px;
  color: var(--color-text-placeholder);
}

.breadcrumb-current {
  color: var(--color-text-primary);
}

/* ===== 主布局 ===== */
.detail-layout {
  display: flex;
  gap: 32px;
  background: #fff;
  padding: 28px;
  border-radius: var(--radius-lg);
  margin-bottom: 20px;
  box-shadow: var(--shadow-sm);
}

/* ===== 左侧图片 ===== */
.detail-gallery {
  flex: 1;
  max-width: 460px;
  min-width: 360px;
}

.main-image-box {
  position: relative;
  width: 100%;
  height: 400px;
  border-radius: var(--radius-md);
  overflow: hidden;
  background: #f5f5f5;
}

.main-image {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform var(--transition-normal);
}

.main-image-box:hover .main-image {
  transform: scale(1.02);
}

.main-image-empty {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  color: var(--color-text-placeholder);
}

.img-nav-arrows {
  position: absolute;
  top: 50%;
  left: 0;
  right: 0;
  transform: translateY(-50%);
  display: flex;
  justify-content: space-between;
  padding: 0 12px;
  pointer-events: none;
}

.img-arrow {
  pointer-events: auto;
  width: 36px;
  height: 36px;
  border-radius: 50%;
  border: none;
  background: rgba(255,255,255,0.9);
  color: #333;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all var(--transition-fast);
  box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}

.img-arrow:hover:not(:disabled) {
  background: #fff;
  box-shadow: 0 4px 16px rgba(0,0,0,0.15);
  transform: scale(1.1);
}

.img-arrow:disabled {
  opacity: 0.4;
  cursor: default;
}

.img-counter {
  position: absolute;
  bottom: 12px;
  right: 12px;
  background: rgba(0,0,0,0.5);
  color: #fff;
  padding: 4px 10px;
  border-radius: 12px;
  font-size: 12px;
  backdrop-filter: blur(4px);
}

.thumb-list {
  display: flex;
  gap: 8px;
  margin-top: 12px;
}

.thumb-item {
  width: 60px;
  height: 60px;
  border-radius: 8px;
  overflow: hidden;
  cursor: pointer;
  border: 2px solid transparent;
  transition: all var(--transition-fast);
  flex-shrink: 0;
}

.thumb-item:hover {
  border-color: var(--color-primary-light);
}

.thumb-item.active {
  border-color: var(--color-primary);
  box-shadow: 0 0 0 3px rgba(255, 149, 0, 0.15);
}

.thumb-item img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

/* ===== 右侧信息 ===== */
.detail-info {
  flex: 1;
  display: flex;
  flex-direction: column;
}

.info-status {
  margin-bottom: 8px;
}

.goods-title {
  font-size: 24px;
  font-weight: 700;
  color: var(--color-text-primary);
  line-height: 1.4;
  margin-bottom: 20px;
}

/* 价格区 */
.price-box {
  background: linear-gradient(135deg, #FFF8F0, #FFF0E0);
  border-radius: var(--radius-md);
  padding: 20px 24px;
  margin-bottom: 16px;
}

.price-main {
  display: flex;
  align-items: baseline;
  gap: 4px;
}

.price-symbol {
  font-size: 20px;
  color: #FF4757;
  font-weight: 600;
}

.price-number {
  font-size: 36px;
  font-weight: 800;
  color: #FF4757;
  letter-spacing: -1px;
  line-height: 1;
}

.price-original {
  margin-top: 8px;
  display: flex;
  align-items: center;
  gap: 8px;
}

.original-label {
  font-size: 12px;
  color: #fff;
  background: var(--color-text-secondary);
  padding: 2px 8px;
  border-radius: 4px;
}

.original-value {
  font-size: 15px;
  color: var(--color-text-secondary);
  text-decoration: line-through;
}

.price-saved {
  margin-top: 6px;
  font-size: 13px;
  color: var(--color-primary);
  font-weight: 500;
}

/* 元信息 */
.meta-row {
  display: flex;
  gap: 24px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}

.meta-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  color: var(--color-text-secondary);
}

.divider {
  height: 1px;
  background: var(--color-border);
  margin: 4px 0 16px;
}

/* 卖家卡片 */
.seller-card {
  background: var(--color-bg);
  border-radius: var(--radius-md);
  padding: 16px;
  margin-bottom: 20px;
  transition: all var(--transition-fast);
}

.seller-card:hover {
  background: #fff;
  box-shadow: var(--shadow-md);
}

.seller-link {
  display: flex;
  align-items: center;
  gap: 14px;
  text-decoration: none;
  color: inherit;
}

.seller-avatar {
  border: 2px solid var(--color-primary-light);
}

.seller-detail {
  flex: 1;
}

.seller-name {
  font-size: 16px;
  font-weight: 600;
  color: var(--color-text-primary);
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}

.seller-badge {
  font-size: 11px;
  background: linear-gradient(135deg, #FFB800, #FF9500);
  color: #fff;
  padding: 2px 8px;
  border-radius: 10px;
  font-weight: 500;
}

.seller-credit {
  display: flex;
  align-items: center;
  gap: 8px;
}

.credit-text {
  font-size: 12px;
  color: var(--color-text-secondary);
}

/* 操作区 */
.action-area {
  margin-top: auto;
}

.remark-input-wrapper {
  margin-bottom: 14px;
}

.action-buttons {
  display: flex;
  gap: 12px;
}

.btn-fav {
  flex-shrink: 0;
}

.btn-fav.favorited {
  background: #FFF8E1;
  border-color: #FFA502;
  color: #FF9500;
}

.btn-buy {
  flex: 1;
  height: 48px;
  font-size: 17px;
  font-weight: 700;
  background: linear-gradient(135deg, #FF4757, #FF6B77) !important;
  border: none !important;
  box-shadow: 0 4px 16px rgba(255, 71, 87, 0.3);
  transition: all var(--transition-normal);
}

.btn-buy:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 24px rgba(255, 71, 87, 0.45) !important;
}

.login-hint-card {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 20px;
  background: var(--color-bg);
  border-radius: var(--radius-md);
  color: var(--color-text-secondary);
  margin-top: auto;
}

.login-hint-card a {
  color: var(--color-primary);
  font-weight: 600;
}

/* ===== 详情区块 ===== */
.detail-section {
  background: #fff;
  padding: 28px;
  border-radius: var(--radius-lg);
  margin-bottom: 20px;
  box-shadow: var(--shadow-sm);
}

.section-title-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 16px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--color-border);
}

.section-title-bar h3 {
  font-size: 18px;
  font-weight: 700;
  color: var(--color-text-primary);
}

.review-count-badge {
  font-size: 13px;
  color: var(--color-text-secondary);
  background: var(--color-bg);
  padding: 4px 12px;
  border-radius: 12px;
}

.description-content {
  font-size: 15px;
  color: #555;
  line-height: 2;
  white-space: pre-wrap;
}

.empty-state-small {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 40px 0;
  color: var(--color-text-secondary);
  font-size: 14px;
}

/* 评价列表 */
.review-item {
  padding: 18px 0;
  border-bottom: 1px solid var(--color-border-light);
}

.review-item:last-child {
  border-bottom: none;
}

.review-top {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 10px;
}

.review-avatar {
  flex-shrink: 0;
}

.review-meta {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.review-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--color-text-primary);
}

.review-date {
  font-size: 12px;
  color: var(--color-text-placeholder);
}

.review-body {
  font-size: 14px;
  color: #555;
  line-height: 1.7;
  padding-left: 48px;
}

/* 错误状态 */
.detail-error {
  margin-bottom: 20px;
}

.error-card {
  background: #fff;
  border-radius: var(--radius-lg);
  padding: 60px 40px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 16px;
  color: var(--color-text-secondary);
  font-size: 15px;
  box-shadow: var(--shadow-sm);
}
</style>
