<template>
  <div class="pricing-assistant" v-loading="loading">
    <!-- 标题栏 -->
    <div class="pa-header">
      <div class="pa-title">
        <span class="pa-icon">🤖</span>
        <span>AI 智能定价助手</span>
        <el-tag v-if="source" :type="degraded ? 'warning' : 'success'" size="small" effect="plain">
          {{ source }}
        </el-tag>
      </div>
      <span v-if="latencyMs" class="pa-latency">{{ latencyMs.toFixed(1) }} ms</span>
    </div>

    <!-- 未填写足够信息 -->
    <div v-if="!result" class="pa-empty">
      <p>填写<b>品类</b>与<b>原价</b>后，AI 将自动为你估算合理售价区间</p>
      <p class="pa-hint">建议同时填写使用时长与成色，估算更准确</p>
    </div>

    <!-- 结果 -->
    <div v-else class="pa-body">
      <!-- 建议价 -->
      <div class="pa-main">
        <div class="pa-price-block">
          <div class="pa-label">建议售价</div>
          <div class="pa-price">
            <span class="sym">¥</span>{{ fmt(result.p50) }}
          </div>
        </div>
        <div class="pa-range-block">
          <div class="pa-label">合理区间（80% 置信）</div>
          <div class="pa-range">¥{{ fmt(result.p10) }} ~ ¥{{ fmt(result.p90) }}</div>
          <div class="pa-sub">较稳妥区间：¥{{ fmt(result.p25) }} ~ ¥{{ fmt(result.p75) }}</div>
        </div>
      </div>

      <!-- 区间可视化 -->
      <div class="pa-bar">
        <div class="pa-bar-track">
          <div class="pa-bar-inner"
               :style="{ left: barLeft + '%', width: barWidth + '%' }"></div>
          <div class="pa-bar-marker" :style="{ left: barMarker + '%' }">
            <div class="pa-bar-marker-dot"></div>
            <div class="pa-bar-marker-label">¥{{ fmt(result.p50) }}</div>
          </div>
        </div>
        <div class="pa-bar-scale">
          <span>¥{{ fmt(result.p10) }}</span>
          <span>¥{{ fmt(result.p90) }}</span>
        </div>
      </div>

      <!-- 影响因素 -->
      <div v-if="result.factors && result.factors.length" class="pa-factors">
        <div class="pa-factors-title">为什么是这个价？</div>
        <div class="pa-factor-list">
          <div v-for="(f, i) in result.factors" :key="i" class="pa-factor">
            <span class="pa-factor-name">{{ f.feature }}</span>
            <span class="pa-factor-value">{{ f.value }}</span>
            <span class="pa-factor-impact"
                  :class="impactClass(f)">
              {{ impactText(f) }}
            </span>
          </div>
        </div>
      </div>

      <!-- 决策价：收益/成交权衡 -->
      <div v-if="result.decision" class="pa-decision">
        <div class="pa-decision-head">
          <span class="pa-decision-label">收益优先价</span>
          <span class="pa-decision-price">¥{{ fmt(result.decision.optimalPrice) }}</span>
          <el-button size="small" type="primary" plain
                     @click="applyPrice(result.decision.optimalPrice)">采用</el-button>
        </div>
        <div class="pa-decision-meta">
          30 天成交概率 <b>{{ pct(result.decision.saleProb30d) }}</b>
          （建议价处 {{ pct(result.decision.saleProbAtFair) }}）
          · 期望收益 <b>{{ signed(result.decision.revenueLiftPct) }}</b>
        </div>
        <div class="pa-decision-fast">
          <span>快速出手价 ¥{{ fmt(result.decision.fastSellPrice) }}
            （30 天成交 {{ pct(result.decision.saleProbAtFast) }}）</span>
          <el-button size="small" text type="primary"
                     @click="applyPrice(result.decision.fastSellPrice)">采用</el-button>
        </div>
        <p class="pa-decision-note">{{ result.decision.note }}</p>
      </div>

      <!-- 一键采用 -->
      <div class="pa-actions">
        <el-button type="primary" size="small" @click="applyPrice(result.p50)">
          采用建议价 ¥{{ fmt(result.p50) }}
        </el-button>
        <el-button size="small" @click="applyPrice(result.p25)">
          保守 ¥{{ fmt(result.p25) }}
        </el-button>
        <el-button size="small" @click="applyPrice(result.p75)">
          进取 ¥{{ fmt(result.p75) }}
        </el-button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { priceSuggest } from '../api/ai'

const props = defineProps({
  // 表单数据，由父组件传入
  form: { type: Object, required: true }
})
const emit = defineEmits(['apply'])

const loading = ref(false)
const result = ref(null)
const source = ref('')
const degraded = ref(false)
const latencyMs = ref(0)

let debounceTimer = null

/** 判断信息是否足够发起预测 */
function canPredict() {
  return props.form.categoryId && Number(props.form.originalPrice) > 0
}

async function fetchPrediction() {
  if (!canPredict()) {
    result.value = null
    return
  }
  loading.value = true
  try {
    const res = await priceSuggest({
      categoryId: props.form.categoryId,
      originalPrice: Number(props.form.originalPrice),
      useMonths: Number(props.form.useMonths) || 0,
      conditionRank: Number(props.form.conditionRank ?? 2),
      hasAccessory: props.form.hasAccessory ? 1 : 0,
      brandKnown: props.form.brand ? 1 : 0,
      imageCount: (props.form.images || []).length || 1,
      // title 与 description 都是训练特征（title_len / desc_len / TF-IDF），
      // 必须传入，否则在线特征与训练特征不一致，预测会偏移 2~5%。
      title: props.form.title || '',
      description: props.form.description || ''
    })
    result.value = res
    source.value = res.source || ''
    degraded.value = !!res.degraded
    latencyMs.value = res.latencyMs || 0
  } catch (e) {
    // 请求失败时不显示结果，父组件已有全局错误提示
    result.value = null
  } finally {
    loading.value = false
  }
}

/** 表单变化时防抖请求 */
watch(
  () => [
    props.form.categoryId,
    props.form.originalPrice,
    props.form.useMonths,
    props.form.conditionRank,
    props.form.hasAccessory,
    props.form.brand,
    // title/description 也是模型输入特征，变化时需重新预测
    props.form.title,
    props.form.description
  ],
  () => {
    clearTimeout(debounceTimer)
    debounceTimer = setTimeout(fetchPrediction, 450)
  },
  { immediate: true }
)

function applyPrice(v) {
  emit('apply', Number(v))
}

function fmt(v) {
  if (v === null || v === undefined) return '--'
  return Number(v).toFixed(2)
}

// ---- 区间可视化位置 ----
const barLeft = computed(() => {
  if (!result.value) return 0
  return 10   // p10 固定画在 10% 处，p90 在 90%
})
const barWidth = computed(() => (result.value ? 80 : 0))
const barMarker = computed(() => {
  if (!result.value) return 50
  const { p10, p50, p90 } = result.value
  const span = p90 - p10
  if (span <= 0) return 50
  const ratio = (p50 - p10) / span
  return 10 + ratio * 80
})

function impactClass(f) {
  if (f.direction === '推高') return 'up'
  if (f.direction === '拉低') return 'down'
  return 'flat'
}

function impactText(f) {
  const p = Number(f.impact_pct ?? f.impactPct ?? 0)
  if (f.direction === '定价基准') return '基准'
  if (f.direction === '持平' || p === 0) return '持平'
  const sign = p > 0 ? '+' : ''
  return `${sign}${p}%`
}

function pct(v) {
  if (v === null || v === undefined) return '--'
  return (Number(v) * 100).toFixed(1) + '%'
}

function signed(v) {
  if (v === null || v === undefined) return '--'
  const n = Number(v)
  return `${n > 0 ? '+' : ''}${n.toFixed(1)}%`
}
</script>

<style scoped>
.pricing-assistant {
  background: linear-gradient(135deg, #f0f7ff 0%, #f5f0ff 100%);
  border: 1px solid #d9e6ff;
  border-radius: var(--radius-md);
  padding: 16px 18px;
  margin-bottom: 18px;
}

.pa-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 14px;
}

.pa-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 15px;
  font-weight: 600;
  color: #2c3e50;
}

.pa-icon { font-size: 18px; }

.pa-latency {
  font-size: 12px;
  color: #8492a6;
  font-family: monospace;
}

.pa-empty {
  text-align: center;
  padding: 14px 0;
  color: #8492a6;
  font-size: 13px;
  line-height: 1.9;
}
.pa-hint { font-size: 12px; color: #a8b2c1; }

.pa-body { display: flex; flex-direction: column; gap: 14px; }

.pa-main {
  display: flex;
  gap: 26px;
  align-items: flex-end;
  flex-wrap: wrap;
}

.pa-label {
  font-size: 12px;
  color: #8492a6;
  margin-bottom: 4px;
}

.pa-price {
  font-size: 30px;
  font-weight: 800;
  color: #2b6cb0;
  line-height: 1.1;
}
.pa-price .sym { font-size: 17px; margin-right: 2px; }

.pa-range {
  font-size: 17px;
  font-weight: 600;
  color: #2c3e50;
}
.pa-sub { font-size: 12px; color: #8492a6; margin-top: 3px; }

/* ---- 区间条 ---- */
.pa-bar { padding: 0 4px; }
.pa-bar-track {
  position: relative;
  height: 8px;
  background: #e4ecf7;
  border-radius: 4px;
}
.pa-bar-inner {
  position: absolute;
  top: 0;
  height: 100%;
  background: linear-gradient(90deg, #7fb3f0, #2b6cb0);
  border-radius: 4px;
  transition: all 0.35s ease;
}
.pa-bar-marker {
  position: absolute;
  top: -4px;
  transform: translateX(-50%);
  transition: left 0.35s ease;
}
.pa-bar-marker-dot {
  width: 16px;
  height: 16px;
  background: #fff;
  border: 3px solid #2b6cb0;
  border-radius: 50%;
  box-shadow: 0 1px 4px rgba(0,0,0,0.15);
}
.pa-bar-marker-label {
  position: absolute;
  top: 20px;
  left: 50%;
  transform: translateX(-50%);
  font-size: 11px;
  color: #2b6cb0;
  font-weight: 600;
  white-space: nowrap;
}
.pa-bar-scale {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: #a8b2c1;
  margin-top: 24px;
}

/* ---- 影响因素 ---- */
.pa-factors {
  background: rgba(255,255,255,0.72);
  border-radius: 8px;
  padding: 12px 14px;
}
.pa-factors-title {
  font-size: 13px;
  font-weight: 600;
  color: #2c3e50;
  margin-bottom: 9px;
}
.pa-factor-list { display: flex; flex-direction: column; gap: 7px; }
.pa-factor {
  display: flex;
  align-items: center;
  font-size: 12.5px;
  gap: 10px;
}
.pa-factor-name { color: #5a6b7f; min-width: 74px; }
.pa-factor-value { color: #2c3e50; flex: 1; }
.pa-factor-impact {
  font-weight: 700;
  font-family: monospace;
  min-width: 54px;
  text-align: right;
}
.pa-factor-impact.up { color: #e6534f; }
.pa-factor-impact.down { color: #2e9e6b; }
.pa-factor-impact.flat { color: #a8b2c1; }

/* ---- 决策价 ---- */
.pa-decision {
  background: rgba(255,255,255,0.72);
  border-radius: 8px;
  padding: 12px 14px;
}
.pa-decision-head {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
.pa-decision-label {
  font-size: 13px;
  font-weight: 600;
  color: #2c3e50;
}
.pa-decision-price {
  font-size: 22px;
  font-weight: 800;
  color: #2b6cb0;
  margin-right: auto;
}
.pa-decision-meta {
  font-size: 12px;
  color: #5a6b7f;
  margin-top: 5px;
  line-height: 1.7;
}
.pa-decision-meta b { color: #2c3e50; }
.pa-decision-fast {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 4px;
  font-size: 12px;
  color: #5a6b7f;
}
.pa-decision-note {
  margin: 6px 0 0;
  font-size: 11.5px;
  color: #8a97a8;
  line-height: 1.6;
}

/* ---- 操作 ---- */
.pa-actions { display: flex; gap: 8px; flex-wrap: wrap; }
</style>
