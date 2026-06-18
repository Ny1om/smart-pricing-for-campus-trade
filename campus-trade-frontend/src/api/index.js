import axios from 'axios'
import { ElMessage } from 'element-plus'

const api = axios.create({
  baseURL: '/api',
  timeout: 15000
})

api.interceptors.request.use(config => {
  const token = localStorage.getItem('token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

api.interceptors.response.use(
  response => {
    const res = response.data
    if (res.code === 200) {
      return res.data
    }
    // Business error: server returned non-200 code in JSON body
    const msg = res.message || '请求失败'
    ElMessage.error(msg)
    return Promise.reject(new Error(msg))
  },
  error => {
    // 401: token expired
    if (error.response?.status === 401) {
      localStorage.removeItem('token')
      localStorage.removeItem('user')
      window.location.href = '/login'
      return Promise.reject(error)
    }
    // Try to extract server error message from response body
    let msg = '网络错误'
    if (error.response?.data) {
      if (typeof error.response.data === 'string') {
        // Sometimes Spring returns HTML or plain text error
        msg = '服务器错误(500)'
      } else if (error.response.data.message) {
        msg = error.response.data.message
      } else if (error.response.data.error) {
        msg = error.response.data.error
      } else {
        msg = `服务器错误(${error.response.status})`
      }
    } else if (!error.response) {
      msg = '网络连接异常，请检查后端服务是否启动'
    } else {
      msg = `请求失败(${error.response.status})`
    }
    ElMessage.error(msg)
    // Attach the message to the error so components can display it
    error.displayMessage = msg
    return Promise.reject(error)
  }
)

export default api
