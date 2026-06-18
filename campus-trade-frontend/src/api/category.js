import api from './index'

export function getCategories() {
  return api.get('/category')
}

export function addCategory(name) {
  return api.post('/category', { name })
}

export function updateCategory(id, name) {
  return api.put(`/category/${id}`, { name })
}

export function deleteCategory(id) {
  return api.delete(`/category/${id}`)
}
