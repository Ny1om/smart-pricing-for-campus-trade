import api from './index'

export function sendMessage(data) {
  return api.post('/message', data)
}

export function getMessages(orderId) {
  return api.get(`/message/${orderId}`)
}
