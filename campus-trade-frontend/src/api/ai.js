import api from './index'

/** 发布页实时定价预测 */
export function priceSuggest(data) {
  return api.post('/ai/price-suggest', data)
}

/** 获取指定商品的定价建议 */
export function priceSuggestForGoods(goodsId) {
  return api.get(`/ai/price-suggest/${goodsId}`)
}

/** AI 服务状态（演示降级能力用） */
export function aiStatus() {
  return api.get('/ai/status')
}
