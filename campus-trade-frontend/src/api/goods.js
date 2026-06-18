import api from './index'

export function searchGoods(params) {
  return api.post('/goods/search', params)
}

export function getGoodsDetail(id) {
  return api.get(`/goods/${id}`)
}

export function publishGoods(data) {
  return api.post('/goods', data)
}

export function updateGoods(id, data) {
  return api.put(`/goods/${id}`, data)
}

export function deleteGoods(id) {
  return api.delete(`/goods/${id}`)
}

export function getMyGoods(page, size) {
  return api.get('/goods/my', { params: { page, size } })
}

export function uploadImages(files) {
  const formData = new FormData()
  files.forEach(f => formData.append('files', f))
  return api.post('/goods/upload-images', formData)
}
