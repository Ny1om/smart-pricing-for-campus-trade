import api from './index'

export function addFavorite(goodsId) {
  return api.post('/favorite', { goodsId })
}

export function removeFavorite(goodsId) {
  return api.delete(`/favorite/${goodsId}`)
}

export function getMyFavorites() {
  return api.get('/favorite')
}

export function checkFavorite(goodsId) {
  return api.get(`/favorite/check/${goodsId}`)
}
