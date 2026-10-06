<template>
  <section v-if="items.length" class="recommend-section">
    <div class="rec-header">
      <div class="rec-title-wrap">
        <h3 class="rec-title">
          <span class="rec-icon">✨</span>
          {{ title }}
        </h3>
        <span class="rec-subtitle">{{ subtitle }}</span>
      </div>
      <el-tag v-if="sourceLabel" :type="sourceType" size="small" effect="plain">
        {{ sourceLabel }}
      </el-tag>
    </div>

    <div class="rec-grid" ref="gridRef">
      <div
        v-for="(g, i) in items"
        :key="g.id"
        class="rec-card"
        :ref="el => setCardRef(el, i)"
        @click="goDetail(g)"
      >
        <div class="rec-img-wrap">
          <img v-if="firstImage(g) && !failed.has(g.id)"
               :src="firstImage(g)" class="rec-img" @error="onImgError(g)" />
          <div v-else class="rec-img-placeholder">
            <el-icon :size="34" color="#dcdfe6"><PictureFilled /></el-icon>
          </div>
          <div class="rec-price">
            <span class="sym">¥</span>{{ g.price }}
          </div>
          <div v-if="g.score" class="rec-score">匹配 {{ (g.score * 100).toFixed(0) }}</div>
        </div>
        <div class="rec-body">
          <div class="rec-name" :title="g.title">{{ g.title }}</div>
          <div class="rec-meta">
            <span class="rec-src">{{ g.recallSource || g.source || '' }}</span>
            <span v-if="g.viewCount" class="rec-views">
              <el-icon :size="12"><View /></el-icon>{{ g.viewCount }}
            </span>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { PictureFilled, View } from '@element-plus/icons-vue'
import { recommendHome } from '../api/recommend'
import { observeExposure, trackClick } from '../utils/track'

const props = defineProps({
  title: { type: String, default: '猜你喜欢' },
  subtitle: { type: String, default: '基于你的浏览与收藏行为智能推荐' },
  limit: { type: Number, default: 12 }
})

const router = useRouter()
const items = ref([])
const sourceLabel = ref('')
const failed = ref(new Set())
const gridRef = ref(null)
const cardRefs = ref([])
let observer = null

const sourceType = computed(() => {
  if (sourceLabel.value === '个性化推荐') return 'success'
  if (sourceLabel.value === '热门推荐') return 'warning'
  return 'info'
})

function setCardRef(el, i) {
  if (el) cardRefs.value[i] = el
}

function firstImage(g) {
  try {
    const imgs = JSON.parse(g.images || '[]')
    return imgs[0] || ''
  } catch {
    return ''
  }
}

function onImgError(g) {
  failed.value = new Set([...failed.value, g.id])
}

function goDetail(g) {
  // 点击埋点：位置即当前推荐列表中的下标
  const pos = items.value.findIndex(x => x.id === g.id)
  trackClick(g.id, pos >= 0 ? pos : 0, 'HOME')
  router.push(`/goods/${g.id}`)
}

async function load() {
  try {
    const res = await recommendHome(props.limit)
    items.value = Array.isArray(res) ? res : []
    // 来源统计：若全部为个性化则标注个性化
    const sources = new Set(items.value.map(x => x.source))
    if (sources.has('个性化推荐')) sourceLabel.value = '个性化推荐'
    else if (sources.has('热门推荐')) sourceLabel.value = '热门推荐'
    else sourceLabel.value = ''

    await nextTick()
    setupObserver()
  } catch (e) {
    items.value = []
  }
}

/** 绑定曝光观察（埋点） */
function setupObserver() {
  if (observer) {
    observer.disconnect()
    observer = null
  }
  const els = cardRefs.value.filter(Boolean)
  const ids = items.value.map(x => x.id)
  if (els.length) {
    observer = observeExposure(els, ids, 'HOME')
  }
}

onMounted(load)

onBeforeUnmount(() => {
  if (observer) observer.disconnect()
})

// 组件复用时（如切换用户）重新加载
defineExpose({ reload: load })
</script>

<style scoped>
.recommend-section {
  margin: 30px 0;
}

.rec-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}

.rec-title-wrap { display: flex; align-items: baseline; gap: 12px; }

.rec-title {
  font-size: 20px;
  font-weight: 700;
  color: var(--color-text-primary);
  display: flex;
  align-items: center;
  gap: 7px;
  margin: 0;
}
.rec-icon { font-size: 19px; }

.rec-subtitle {
  font-size: 12.5px;
  color: var(--color-text-placeholder);
}

.rec-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 16px;
}

.rec-card {
  background: #fff;
  border-radius: var(--radius-md);
  overflow: hidden;
  cursor: pointer;
  transition: all var(--transition-slow);
  box-shadow: var(--shadow-sm);
  border: 1px solid transparent;
}
.rec-card:hover {
  transform: translateY(-5px);
  box-shadow: var(--shadow-hover);
  border-color: #d9e6ff;
}

.rec-img-wrap {
  position: relative;
  height: 150px;
  background: #f5f5f5;
  overflow: hidden;
}
.rec-img { width: 100%; height: 100%; object-fit: cover; transition: transform 0.4s; }
.rec-card:hover .rec-img { transform: scale(1.07); }
.rec-img-placeholder {
  width: 100%; height: 100%;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #f5f5f5, #e8e8e8);
}

.rec-price {
  position: absolute;
  bottom: 0; left: 0; right: 0;
  padding: 16px 10px 7px;
  background: linear-gradient(transparent, rgba(0,0,0,0.55));
  color: #fff;
  font-size: 18px;
  font-weight: 800;
}
.rec-price .sym { font-size: 12px; margin-right: 1px; }

.rec-score {
  position: absolute;
  top: 8px; right: 8px;
  background: rgba(43, 108, 176, 0.85);
  color: #fff;
  font-size: 10.5px;
  padding: 2px 7px;
  border-radius: 9px;
  backdrop-filter: blur(4px);
}

.rec-body { padding: 9px 11px 11px; }

.rec-name {
  font-size: 13.5px;
  color: var(--color-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 7px;
}

.rec-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  color: var(--color-text-placeholder);
}
.rec-src { color: #8fa8c8; }
.rec-views { display: flex; align-items: center; gap: 3px; }
</style>
