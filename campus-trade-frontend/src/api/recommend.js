import api from './index'

/** 首页猜你喜欢 */
export function recommendHome(limit = 12) {
  return api.get('/recommend/home', { params: { limit } })
}

/** 相似商品推荐 */
export function recommendSimilar(goodsId, limit = 8) {
  return api.get(`/recommend/similar/${goodsId}`, { params: { limit } })
}
