import api from './index'

export function createOrder(data) {
  return api.post('/order', data)
}

export function cancelOrder(id) {
  return api.put(`/order/${id}/cancel`)
}

export function confirmOrder(id) {
  return api.put(`/order/${id}/confirm`)
}

export function completeOrder(id) {
  return api.put(`/order/${id}/complete`)
}

export function getBuyOrders() {
  return api.get('/order/buy')
}

export function getSellOrders() {
  return api.get('/order/sell')
}
