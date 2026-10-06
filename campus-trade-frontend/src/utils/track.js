/**
 * 统一埋点 SDK
 *
 * 采集曝光/点击/收藏/下单四类事件，上报到 /api/behavior/report。
 *
 * 设计要点：
 *  1. **曝光用 IntersectionObserver**：只上报真正进入视口的商品，
 *     并记录 position（列表位置）——这是位置偏差校正（IPS/DR）的关键字段。
 *  2. **批量 + 防抖**：事件先入队，定时或达到阈值时批量上报，
 *     避免高频请求拖慢前端。
 *  3. **绝不阻塞业务**：上报失败静默处理，不影响用户体验。
 *  4. **去重**：同一商品在同一场景的曝光只记一次（避免滚动时重复计数）。
 */
import api from '../api'

const QUEUE = []
const FLUSH_INTERVAL = 5000      // 5 秒定时上报
const MAX_QUEUE = 50             // 队列上限，达到即上报
const exposedKeys = new Set()    // 曝光去重

let modelVersion = ''
let timer = null

/** 设置当前推荐结果来自哪个模型版本（用于效果归因） */
export function setModelVersion(v) {
  modelVersion = v || ''
}

/** 记录一个事件 */
export function track(goodsId, event, { position = 0, scene = 'HOME' } = {}) {
  if (!goodsId) return
  QUEUE.push({
    goodsId: Number(goodsId),
    event,
    position: Number(position) || 0,
    scene
  })
  if (QUEUE.length >= MAX_QUEUE) flush()
}

/** 曝光埋点（带去重） */
export function trackExpose(goodsId, position, scene = 'HOME') {
  const key = `${goodsId}-${scene}`
  if (exposedKeys.has(key)) return
  exposedKeys.add(key)
  track(goodsId, 'EXPOSE', { position, scene })
}

export function trackClick(goodsId, position, scene = 'HOME') {
  track(goodsId, 'CLICK', { position, scene })
}

export function trackFavorite(goodsId, position = 0, scene = 'HOME') {
  track(goodsId, 'FAVORITE', { position, scene })
}

export function trackOrder(goodsId, position = 0, scene = 'HOME') {
  track(goodsId, 'ORDER', { position, scene })
}

/** 批量上报 */
export async function flush() {
  if (QUEUE.length === 0) return
  const events = QUEUE.splice(0, QUEUE.length)
  try {
    await api.post('/behavior/report', { events, modelVersion })
  } catch (e) {
    // 埋点失败不影响业务，静默丢弃
    // console.debug('埋点上报失败', e)
  }
}

/** 启动定时上报 */
export function startTracking() {
  if (timer) return
  timer = setInterval(flush, FLUSH_INTERVAL)
  window.addEventListener('beforeunload', flush)
}

export function stopTracking() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

/**
 * 为一批商品元素绑定曝光观察。
 *
 * @param {HTMLElement[]} elements 商品 DOM 元素数组（顺序即列表位置）
 * @param {number[]} goodsIds 与元素一一对应的商品 ID
 * @param {string} scene 场景名
 * @returns {IntersectionObserver} 供调用方在组件卸载时 disconnect
 */
export function observeExposure(elements, goodsIds, scene = 'HOME') {
  if (!elements || elements.length === 0) return null

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return
        const idx = elements.indexOf(entry.target)
        if (idx >= 0 && goodsIds[idx]) {
          trackExpose(goodsIds[idx], idx, scene)
        }
        observer.unobserve(entry.target)   // 曝光一次即可
      })
    },
    { threshold: 0.5 }   // 元素 50% 可见才算曝光
  )

  elements.forEach((el) => el && observer.observe(el))
  return observer
}

export default {
  track, trackExpose, trackClick, trackFavorite, trackOrder,
  flush, startTracking, stopTracking, observeExposure, setModelVersion
}
