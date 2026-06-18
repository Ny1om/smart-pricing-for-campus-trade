import api from './index'

export function createReview(data) {
  return api.post('/review', data)
}

export function getReviewsByGoods(goodsId) {
  return api.get(`/review/goods/${goodsId}`)
}

export function getReviewsByUser(userId) {
  return api.get(`/review/user/${userId}`)
}
