<template>
  <div class="home-page">
    <!-- 顶部横幅区 -->
    <section class="hero-banner">
      <div class="hero-overlay"></div>
      <div class="hero-content">
        <h1 class="hero-title">
          <span class="hero-title-line1">校园二手，淘你所爱</span>
          <span class="hero-title-line2">让每一件好物都有新归宿</span>
        </h1>
        <!-- 搜索栏 -->
        <div class="hero-search">
          <div class="hero-search-box">
            <el-icon class="hero-search-icon" :size="22"><Search /></el-icon>
            <input
              v-model="keyword"
              type="text"
              placeholder="搜索你想要的二手好物..."
              class="hero-search-input"
              @keyup.enter="doSearch"
            />
            <el-button type="primary" size="large" @click="doSearch" class="hero-search-btn" round>
              <el-icon><Search /></el-icon>
              <span>搜索</span>
            </el-button>
          </div>
          <div class="hero-search-tags">
            <span class="hot-tag-label">🔥 热门搜索：</span>
            <span v-for="tag in hotTags" :key="tag" class="hot-tag" @click="keyword = tag; doSearch()">{{ tag }}</span>
          </div>
        </div>
      </div>
      <!-- 浮动装饰元素 -->
      <div class="hero-float float-1">📚</div>
      <div class="hero-float float-2">💻</div>
      <div class="hero-float float-3">🎸</div>
      <div class="hero-float float-4">📱</div>
    </section>

    <!-- 分类图标区 -->
    <section class="category-section">
      <div class="container">
        <div class="section-header">
          <h3 class="section-title">全部分类</h3>
          <span class="section-subtitle">找到你感兴趣的宝贝</span>
        </div>
        <div class="category-icons">
          <div
            class="category-item category-item-all"
            :class="{ active: categoryId === null }"
            @click="categoryId = null; doSearch()"
          >
            <div class="category-icon-box">
              <span class="category-emoji">📦</span>
            </div>
            <span class="category-name">全部</span>
          </div>
          <div
            v-for="cat in categories"
            :key="cat.id"
            class="category-item"
            :class="{ active: categoryId === cat.id }"
            @click="categoryId = categoryId === cat.id ? null : cat.id; doSearch()"
          >
            <div class="category-icon-box">
              <span class="category-emoji">{{ getCategoryIcon(cat.name) }}</span>
            </div>
            <span class="category-name">{{ cat.name }}</span>
          </div>
        </div>
      </div>
    </section>

    <!-- 个性化推荐区（campus-trade 3.0 新增）-->
    <section class="recommend-wrap">
      <div class="container">
        <RecommendList
          ref="recommendRef"
          title="猜你喜欢"
          subtitle="基于你的浏览、收藏与下单行为，由推荐模型实时排序"
          :limit="12"
        />
      </div>
    </section>

    <!-- 商品列表区 -->
    <section class="goods-section">
      <div class="container">
        <div class="section-header">
          <h3 class="section-title">
            {{ categoryId ? getCategoryName(categoryId) : '全部宝贝' }}
          </h3>
          <div class="section-filters">
            <div class="sort-tabs">
              <span
                v-for="s in sortOptions"
                :key="s.value"
                class="sort-tab"
                :class="{ active: sortBy === s.value }"
                @click="sortBy = s.value; doSearch()"
              >{{ s.label }}</span>
            </div>
          </div>
        </div>

        <!-- 骨架屏加载 -->
        <div v-if="loading" class="card-grid">
          <div v-for="n in 8" :key="n" class="skeleton-card">
            <div class="skeleton-img"></div>
            <div class="skeleton-body">
              <div class="skeleton-line skeleton-line-title"></div>
              <div class="skeleton-line skeleton-line-price"></div>
              <div class="skeleton-line skeleton-line-meta"></div>
            </div>
          </div>
        </div>

        <!-- 商品网格 -->
        <div v-else-if="goodsList.length > 0" class="card-grid">
          <div
            v-for="(item, index) in goodsList"
            :key="item.id"
            class="fade-in-up"
            :style="{ animationDelay: `${index * 0.04}s` }"
          >
            <GoodsCard :goods="item" />
          </div>
        </div>

        <!-- 空状态 -->
        <div v-else class="empty-state">
          <el-icon :size="64"><FolderDelete /></el-icon>
          <p class="empty-text">还没有找到相关宝贝</p>
          <p class="empty-hint">换个关键词试试，或者去发布第一个商品吧～</p>
          <el-button type="primary" size="large" round @click="$router.push('/publish')" v-if="isLoggedIn">
            <el-icon><Plus /></el-icon> 发布商品
          </el-button>
        </div>

        <!-- 分页 -->
        <div class="pagination" v-if="total > pageSize">
          <el-pagination
            v-model:current-page="page"
            :page-size="pageSize"
            :total="total"
            layout="prev, pager, next"
            @current-change="doSearch"
            background
          />
        </div>
      </div>
    </section>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onBeforeUnmount, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Search, Plus, FolderDelete } from '@element-plus/icons-vue'
import { searchGoods } from '../api/goods'
import { useAuthStore } from '../stores/auth'
import { getCategories } from '../api/category'
import GoodsCard from '../components/GoodsCard.vue'
import RecommendList from '../components/RecommendList.vue'
import { startTracking, flush } from '../utils/track'

const route = useRoute()
const router = useRouter()

const recommendRef = ref(null)

const keyword = ref('')
const categoryId = ref(null)
const sortBy = ref('time')
const page = ref(1)
const pageSize = 12
const total = ref(0)
const loading = ref(false)

const categories = ref([])
const goodsList = ref([])

const isLoggedIn = useAuthStore().isLoggedIn

const hotTags = ['教材', '手机', '耳机', '自行车', '考研资料', '相机']

const sortOptions = [
  { label: '最新', value: 'time' },
  { label: '价格↑', value: 'price_asc' },
  { label: '价格↓', value: 'price_desc' }
]

function getCategoryIcon(name) {
  const map = {
    '数码': '📱', '电子': '💻', '图书': '📚', '教材': '📖',
    '生活': '🏠', '服饰': '👔', '运动': '⚽', '美妆': '💄',
    '食品': '🍔', '其他': '🎁', '文具': '✏️', '电器': '🔌',
    '乐器': '🎸', '家具': '🪑', '玩具': '🧸', '游戏': '🎮',
    '手机': '📱', '电脑': '💻', '耳机': '🎧', '相机': '📷',
    '自行车': '🚲', '手表': '⌚', '包包': '👜', '鞋子': '👟'
  }
  for (const [key, emoji] of Object.entries(map)) {
    if (name.includes(key)) return emoji
  }
  return '📦'
}

function getCategoryName(id) {
  const cat = categories.value.find(c => c.id === id)
  return cat ? cat.name : '全部'
}

onMounted(async () => {
  // 启动行为埋点定时上报（推荐系统的数据来源）
  startTracking()
  try {
    categories.value = (await getCategories()) || []
  } catch { /* handled by interceptor */ }
  // 读取URL参数
  if (route.query.keyword) {
    keyword.value = route.query.keyword
  }
  await doSearch()
})

// 离开首页时立即上报缓存的行为，避免丢失
onBeforeUnmount(() => {
  flush()
})

// 监听路由query变化
watch(() => route.query.keyword, (val) => {
  if (val) {
    keyword.value = val
    page.value = 1
    doSearch()
  }
})

async function doSearch() {
  loading.value = true
  try {
    const result = await searchGoods({
      keyword: keyword.value,
      categoryId: categoryId.value || null,
      sortBy: sortBy.value,
      page: page.value,
      size: pageSize
    })
    goodsList.value = result.records || []
    total.value = result.total || 0
  } catch {
    /* handled by interceptor */
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
/* ===== 顶部横幅 ===== */
.hero-banner {
  position: relative;
  background: linear-gradient(135deg, #FF9500 0%, #FF6B35 30%, #FF4757 70%, #C0392B 100%);
  padding: 60px 20px 70px;
  overflow: hidden;
  text-align: center;
}

.hero-overlay {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(circle at 20% 50%, rgba(255,255,255,0.1) 0%, transparent 50%),
    radial-gradient(circle at 80% 50%, rgba(255,255,255,0.08) 0%, transparent 50%),
    radial-gradient(circle at 50% 100%, rgba(0,0,0,0.15) 0%, transparent 70%);
}

.hero-content {
  position: relative;
  z-index: 1;
  max-width: 700px;
  margin: 0 auto;
}

.hero-title {
  margin-bottom: 32px;
}

.hero-title-line1 {
  display: block;
  font-size: 36px;
  font-weight: 800;
  color: #fff;
  letter-spacing: 2px;
  text-shadow: 0 2px 8px rgba(0,0,0,0.2);
}

.hero-title-line2 {
  display: block;
  font-size: 17px;
  font-weight: 400;
  color: rgba(255,255,255,0.85);
  margin-top: 10px;
  letter-spacing: 1px;
}

/* 搜索框 */
.hero-search {
  max-width: 560px;
  margin: 0 auto;
}

.hero-search-box {
  display: flex;
  align-items: center;
  background: #fff;
  border-radius: 30px;
  padding: 5px 5px 5px 20px;
  box-shadow: 0 8px 32px rgba(0,0,0,0.18);
  transition: box-shadow var(--transition-normal);
}

.hero-search-box:focus-within {
  box-shadow: 0 8px 40px rgba(0,0,0,0.3);
}

.hero-search-icon {
  color: #c0c4cc;
  flex-shrink: 0;
}

.hero-search-input {
  flex: 1;
  border: none;
  outline: none;
  font-size: 16px;
  padding: 0 14px;
  color: var(--color-text-primary);
  background: transparent;
}

.hero-search-input::placeholder {
  color: var(--color-text-placeholder);
}

.hero-search-btn {
  flex-shrink: 0;
  height: 44px;
  padding: 0 28px !important;
  font-size: 16px !important;
  font-weight: 600 !important;
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  box-shadow: 0 4px 12px rgba(255, 107, 53, 0.4);
  display: flex !important;
  align-items: center;
  gap: 6px;
}

.hero-search-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 20px rgba(255, 107, 53, 0.5);
}

.hero-search-tags {
  margin-top: 16px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  flex-wrap: wrap;
}

.hot-tag-label {
  color: rgba(255,255,255,0.8);
  font-size: 13px;
}

.hot-tag {
  color: rgba(255,255,255,0.9);
  font-size: 13px;
  padding: 4px 12px;
  background: rgba(255,255,255,0.15);
  border-radius: 14px;
  cursor: pointer;
  transition: all var(--transition-fast);
  backdrop-filter: blur(4px);
}

.hot-tag:hover {
  background: rgba(255,255,255,0.3);
  color: #fff;
  transform: translateY(-1px);
}

/* 浮动装饰 */
.hero-float {
  position: absolute;
  font-size: 36px;
  opacity: 0.2;
  animation: floatBubble 6s ease-in-out infinite;
  pointer-events: none;
}
.hero-float.float-1 { top: 15%; left: 8%; animation-delay: 0s; font-size: 44px; }
.hero-float.float-2 { top: 20%; right: 10%; animation-delay: 1.5s; font-size: 38px; }
.hero-float.float-3 { bottom: 20%; left: 12%; animation-delay: 3s; font-size: 32px; }
.hero-float.float-4 { bottom: 15%; right: 8%; animation-delay: 4.5s; font-size: 40px; }

@keyframes floatBubble {
  0%, 100% { transform: translateY(0) rotate(0deg); }
  50% { transform: translateY(-20px) rotate(10deg); }
}

/* ===== 分类区 ===== */
.category-section {
  background: #fff;
  padding: 32px 0;
  border-bottom: 1px solid var(--color-border);
  box-shadow: var(--shadow-sm);
}

.section-header {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 20px;
}

.section-title {
  font-size: var(--font-size-xl);
  font-weight: 700;
  color: var(--color-text-primary);
}

.section-subtitle {
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
}

.category-icons {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
}

.category-item {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  padding: 12px 16px;
  border-radius: var(--radius-md);
  transition: all var(--transition-fast);
  min-width: 80px;
}

.category-item-all .category-icon-box {
  border: 2px dashed var(--color-border);
}

.category-item-all.active .category-icon-box {
  border-color: transparent;
}

.category-item:hover {
  background: var(--color-primary-lighter);
  transform: translateY(-2px);
}

.category-item.active {
  background: var(--color-primary-lighter);
}

.category-item.active .category-icon-box {
  background: linear-gradient(135deg, #FF9500, #FF6B35);
  box-shadow: 0 4px 12px rgba(255, 149, 0, 0.3);
}

.category-item.active .category-emoji {
  transform: scale(1.15);
}

.category-icon-box {
  width: 52px;
  height: 52px;
  border-radius: 14px;
  background: var(--color-bg);
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all var(--transition-normal);
  font-size: 26px;
}

.category-item:hover .category-icon-box {
  background: #fff;
  box-shadow: 0 2px 12px rgba(0,0,0,0.08);
}

.category-name {
  font-size: var(--font-size-xs);
  color: var(--color-text-regular);
  font-weight: 500;
  white-space: nowrap;
}

/* ===== 商品列表区 ===== */
.goods-section {
  padding: 32px 0;
}

.section-filters {
  display: flex;
  align-items: center;
  margin-left: auto;
}

.sort-tabs {
  display: flex;
  gap: 4px;
  background: #fff;
  border-radius: 20px;
  padding: 3px;
  box-shadow: var(--shadow-sm);
}

.sort-tab {
  padding: 6px 18px;
  border-radius: 18px;
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
  cursor: pointer;
  transition: all var(--transition-fast);
  font-weight: 500;
}

.sort-tab:hover {
  color: var(--color-primary);
}

.sort-tab.active {
  background: var(--color-primary);
  color: #fff;
  font-weight: 600;
  box-shadow: 0 2px 8px rgba(255, 149, 0, 0.3);
}

/* ===== 骨架屏 ===== */
.skeleton-card {
  background: #fff;
  border-radius: var(--radius-md);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
}

.skeleton-img {
  width: 100%;
  height: 200px;
  background: linear-gradient(90deg, #f0f0f0 25%, #e8e8e8 50%, #f0f0f0 75%);
  background-size: 200% 100%;
  animation: shimmer 1.5s infinite;
}

.skeleton-body {
  padding: 14px;
}

.skeleton-line {
  height: 14px;
  border-radius: 7px;
  background: linear-gradient(90deg, #f0f0f0 25%, #e8e8e8 50%, #f0f0f0 75%);
  background-size: 200% 100%;
  animation: shimmer 1.5s infinite;
  margin-bottom: 10px;
}

.skeleton-line-title { width: 80%; }
.skeleton-line-price { width: 45%; height: 20px; }
.skeleton-line-meta { width: 55%; height: 12px; }

@keyframes shimmer {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

/* ===== 空状态 ===== */
.empty-text {
  font-size: var(--font-size-lg);
  color: var(--color-text-secondary);
}

.empty-hint {
  font-size: var(--font-size-sm);
  color: var(--color-text-placeholder);
  margin-bottom: 12px;
}
</style>
