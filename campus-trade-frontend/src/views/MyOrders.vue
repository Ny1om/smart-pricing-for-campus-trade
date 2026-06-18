<template>
  <div class="container" v-loading="loading">
    <div class="page-header">
      <h2 class="page-title">我的订单</h2>
    </div>

    <div class="order-tabs-wrapper">
      <el-tabs v-model="activeTab" @tab-change="loadOrders" class="order-tabs">
        <el-tab-pane name="buy">
          <template #label>
            <span class="tab-label">
              <el-icon><ShoppingCartFull /></el-icon> 我买到的
            </span>
          </template>
        </el-tab-pane>
        <el-tab-pane name="sell">
          <template #label>
            <span class="tab-label">
              <el-icon><Sell /></el-icon> 我卖出的
            </span>
          </template>
        </el-tab-pane>
      </el-tabs>
    </div>

    <div v-if="!loading && orders.length === 0" class="empty-state">
      <el-icon :size="56"><Document /></el-icon>
      <span>暂无订单</span>
    </div>

    <div class="order-list">
      <div v-for="order in orders" :key="order.id" class="order-card fade-in-up">
        <!-- 订单头部 -->
        <div class="order-header">
          <div class="order-no">
            <span class="order-no-label">订单号</span>
            <span class="order-no-value">{{ order.orderNo }}</span>
          </div>
          <div class="order-header-right">
            <el-tag :type="statusType(order.status)" effect="plain" round size="small">
              {{ statusLabel(order.status) }}
            </el-tag>
          </div>
        </div>

        <!-- 订单内容 -->
        <div class="order-body" @click="$router.push(`/goods/${order.goodsId}`)">
          <div class="order-img-box">
            <img :src="firstImage(order.goodsImages)" class="order-img" />
          </div>
          <div class="order-info">
            <div class="order-title">{{ order.goodsTitle }}</div>
            <div class="order-price">¥{{ order.goodsPrice }}</div>
            <div class="order-role">
              <el-icon :size="14"><User /></el-icon>
              {{ activeTab === 'buy' ? order.sellerName : order.buyerName }}
            </div>
            <div v-if="order.remark" class="order-remark">
              <el-icon :size="14"><ChatLineSquare /></el-icon>
              {{ order.remark }}
            </div>
          </div>
        </div>

        <!-- 操作按钮 - PENDING -->
        <div class="order-actions" v-if="order.status === 'PENDING'">
          <span v-if="activeTab === 'buy'" class="waiting-hint">
            等待卖家确认
          </span>
          <el-button
            v-else
            type="primary"
            @click="handleConfirm(order)"
            round
          >
            <el-icon><Check /></el-icon> 确认交易
          </el-button>
          <el-button
            type="default"
            @click="handleCancel(order)"
            round
          >
            取消订单
          </el-button>
        </div>

        <!-- 操作按钮 - CONFIRMED -->
        <div class="order-actions" v-if="order.status === 'CONFIRMED'">
          <el-button
            type="primary"
            @click="openChat(order)"
            round
          >
            <el-icon><ChatDotRound /></el-icon> 进入对话
          </el-button>
          <el-button
            type="success"
            @click="handleComplete(order)"
            round
          >
            <el-icon><CircleCheck /></el-icon> 确认完成
          </el-button>
        </div>

        <!-- 操作按钮 - COMPLETED 评价 -->
        <div class="order-actions" v-if="order.status === 'COMPLETED' && !reviewedOrders[order.id]">
          <el-button
            type="warning"
            @click="showReview(order)"
            round
          >
            <el-icon><Star /></el-icon> 去评价
          </el-button>
        </div>
      </div>
    </div>

    <!-- 评价弹窗 -->
    <el-dialog v-model="reviewVisible" title="✍️ 评价交易" width="440px" center>
      <div class="review-dialog-body">
        <div class="review-rate-label">评分</div>
        <el-rate v-model="reviewForm.rating" size="large" />
        <div class="review-content-label">评价内容</div>
        <el-input
          v-model="reviewForm.content"
          type="textarea"
          :rows="3"
          placeholder="说说你的交易体验，帮助其他同学参考..."
        />
      </div>
      <template #footer>
        <el-button @click="reviewVisible = false" round>取消</el-button>
        <el-button type="primary" @click="submitReview" :loading="reviewing" round>
          提交评价
        </el-button>
      </template>
    </el-dialog>

    <!-- 聊天弹窗 -->
    <el-dialog v-model="chatVisible" :title="'💬 交易对话 - ' + chatOrder?.goodsTitle" width="520px" center @close="closeChat">
      <div class="chat-container">
        <div class="chat-messages" ref="chatMsgBox">
          <div v-if="messages.length === 0" class="chat-empty">
            <el-icon :size="40"><ChatLineSquare /></el-icon>
            <span>开始商量见面地点和付款方式吧~</span>
          </div>
          <div
            v-for="msg in messages"
            :key="msg.id"
            class="chat-msg"
            :class="{ 'chat-msg-self': msg.senderId === currentUserId }"
          >
            <div class="chat-msg-sender">{{ msg.senderName }}</div>
            <div class="chat-msg-bubble">{{ msg.content }}</div>
            <div class="chat-msg-time">{{ formatTime(msg.createdAt) }}</div>
          </div>
        </div>
        <div class="chat-input-box">
          <el-input
            v-model="chatInput"
            placeholder="输入消息..."
            maxlength="500"
            show-word-limit
            @keyup.enter="sendMessage"
          />
          <el-button type="primary" @click="sendMessage" :loading="sending">
            发送
          </el-button>
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, reactive, onMounted, onUnmounted, nextTick } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  ShoppingCartFull, Sell, Document, User, ChatLineSquare,
  Check, Star, ChatDotRound, CircleCheck
} from '@element-plus/icons-vue'
import { getBuyOrders, getSellOrders, cancelOrder, confirmOrder, completeOrder } from '../api/order'
import { createReview } from '../api/review'
import { sendMessage as apiSendMessage, getMessages } from '../api/message'

const activeTab = ref('buy')
const orders = ref([])
const reviewVisible = ref(false)
const reviewing = ref(false)
const currentOrder = ref(null)
const reviewedOrders = reactive({})
const loading = ref(false)

// 聊天相关
const chatVisible = ref(false)
const chatOrder = ref(null)
const messages = ref([])
const chatInput = ref('')
const sending = ref(false)
const chatMsgBox = ref(null)
let chatTimer = null

// 当前用户ID（从localStorage解析）
const currentUserId = ref(Number(localStorage.getItem('userId') || '0'))

const reviewForm = reactive({ rating: 5, content: '' })

function firstImage(images) {
  try {
    const imgs = JSON.parse(images || '[]')
    return imgs[0] || ''
  } catch { return '' }
}

function statusType(status) {
  return { PENDING: 'warning', CONFIRMED: 'primary', COMPLETED: 'success', CANCELLED: 'info' }[status] || 'info'
}

function statusLabel(status) {
  return { PENDING: '等待卖家确认', CONFIRMED: '已确认(可聊天)', COMPLETED: '已完成', CANCELLED: '已取消' }[status] || status
}

function formatTime(dateStr) {
  if (!dateStr) return ''
  const date = new Date(dateStr)
  const pad = n => String(n).padStart(2, '0')
  return `${pad(date.getHours())}:${pad(date.getMinutes())}`
}

async function loadOrders() {
  loading.value = true
  try {
    if (activeTab.value === 'buy') {
      orders.value = (await getBuyOrders()) || []
    } else {
      orders.value = (await getSellOrders()) || []
    }
  } catch {
    /* handled by interceptor */
  } finally {
    loading.value = false
  }
}

async function handleCancel(order) {
  const res = await ElMessageBox.confirm(
    '确认取消该订单？商品将重新上架',
    '提示',
    { confirmButtonText: '确认取消', cancelButtonText: '返回', type: 'warning' }
  ).catch(() => false)
  if (!res) return
  try {
    await cancelOrder(order.id)
    ElMessage.success('订单已取消')
    loadOrders()
  } catch {/* handled */}
}

async function handleConfirm(order) {
  try {
    await confirmOrder(order.id)
    ElMessage.success('已确认交易，等待对方确认')
    loadOrders()
  } catch {/* handled */}
}

async function handleComplete(order) {
  try {
    await completeOrder(order.id)
    ElMessage.success('订单已完成')
    loadOrders()
  } catch {/* handled */}
}

function showReview(order) {
  currentOrder.value = order
  reviewForm.rating = 5
  reviewForm.content = ''
  reviewVisible.value = true
}

async function submitReview() {
  reviewing.value = true
  try {
    await createReview({
      orderId: currentOrder.value.id,
      rating: reviewForm.rating,
      content: reviewForm.content
    })
    ElMessage.success('评价成功 ⭐')
    reviewVisible.value = false
    reviewedOrders[currentOrder.value.id] = true
  } catch {/* handled */} finally {
    reviewing.value = false
  }
}

// ===== 聊天功能 =====

async function openChat(order) {
  chatOrder.value = order
  chatVisible.value = true
  await loadMessages()
  startPolling()
}

async function loadMessages() {
  if (!chatOrder.value) return
  try {
    messages.value = (await getMessages(chatOrder.value.id)) || []
    await nextTick()
    scrollToBottom()
  } catch {/* handled */}
}

function startPolling() {
  stopPolling()
  chatTimer = setInterval(loadMessages, 3000)
}

function stopPolling() {
  if (chatTimer) {
    clearInterval(chatTimer)
    chatTimer = null
  }
}

function closeChat() {
  stopPolling()
  chatOrder.value = null
  messages.value = []
  chatInput.value = ''
}

async function sendMessage() {
  const text = chatInput.value.trim()
  if (!text || !chatOrder.value) return
  sending.value = true
  try {
    await apiSendMessage({ orderId: chatOrder.value.id, content: text })
    chatInput.value = ''
    await loadMessages()
  } catch {/* handled */} finally {
    sending.value = false
  }
}

function scrollToBottom() {
  if (chatMsgBox.value) {
    chatMsgBox.value.scrollTop = chatMsgBox.value.scrollHeight
  }
}

onMounted(() => {
  // 从 localStorage 获取 userId
  try {
    const user = JSON.parse(localStorage.getItem('user') || '{}')
    if (user.id) currentUserId.value = user.id
  } catch {}
  loadOrders()
})

onUnmounted(() => {
  stopPolling()
})
</script>

<style scoped>
.page-header {
  margin-bottom: 4px;
}

.order-tabs-wrapper {
  background: #fff;
  border-radius: var(--radius-md);
  padding: 0 20px;
  margin-bottom: 20px;
  box-shadow: var(--shadow-sm);
}

.tab-label {
  display: flex;
  align-items: center;
  gap: 6px;
}

.order-header-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.confirm-tag {
  font-size: 12px;
}

/* 订单卡片 */
.order-card {
  background: #fff;
  border-radius: var(--radius-md);
  padding: 20px 24px;
  margin-bottom: 14px;
  box-shadow: var(--shadow-sm);
  transition: all var(--transition-fast);
}

.order-card:hover {
  box-shadow: var(--shadow-md);
}

.order-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--color-border-light);
}

.order-no-label {
  font-size: 12px;
  color: var(--color-text-placeholder);
  margin-right: 8px;
}

.order-no-value {
  font-size: 13px;
  color: var(--color-text-regular);
  font-family: monospace;
}

.order-body {
  display: flex;
  gap: 16px;
  padding: 16px 0;
  cursor: pointer;
}

.order-img-box {
  width: 88px;
  height: 88px;
  border-radius: var(--radius-sm);
  overflow: hidden;
  background: #f5f5f5;
  flex-shrink: 0;
}

.order-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.order-info {
  flex: 1;
}

.order-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--color-text-primary);
  margin-bottom: 6px;
}

.order-price {
  font-size: 20px;
  font-weight: 700;
  color: #FF4757;
  margin-bottom: 4px;
}

.order-role {
  font-size: 13px;
  color: var(--color-text-secondary);
  display: flex;
  align-items: center;
  gap: 4px;
}

.order-remark {
  font-size: 13px;
  color: var(--color-text-placeholder);
  margin-top: 4px;
  display: flex;
  align-items: center;
  gap: 4px;
}

.order-actions {
  display: flex;
  justify-content: flex-end;
  align-items: center;
  gap: 10px;
  padding-top: 12px;
  border-top: 1px solid var(--color-border-light);
}

.waiting-hint {
  font-size: 13px;
  color: var(--color-text-secondary);
  margin-right: auto;
}

/* 评价弹窗 */
.review-dialog-body {
  padding: 8px 0;
}

.review-rate-label,
.review-content-label {
  font-size: 14px;
  font-weight: 500;
  color: var(--color-text-primary);
  margin-bottom: 8px;
}

.review-content-label {
  margin-top: 20px;
}

/* ===== 聊天弹窗样式 ===== */
.chat-container {
  display: flex;
  flex-direction: column;
  height: 420px;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 12px 4px;
  background: #F7F8FA;
  border-radius: var(--radius-sm);
  margin-bottom: 12px;
}

.chat-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 100%;
  color: var(--color-text-placeholder);
  gap: 10px;
  font-size: 14px;
}

.chat-msg {
  margin-bottom: 14px;
  padding: 0 8px;
}

.chat-msg-self {
  text-align: right;
}

.chat-msg-sender {
  font-size: 12px;
  color: var(--color-text-secondary);
  margin-bottom: 2px;
}

.chat-msg-bubble {
  display: inline-block;
  max-width: 80%;
  padding: 10px 14px;
  border-radius: 16px;
  font-size: 14px;
  line-height: 1.5;
  word-break: break-word;
  background: #fff;
  color: var(--color-text-primary);
  box-shadow: var(--shadow-sm);
}

.chat-msg-self .chat-msg-bubble {
  background: var(--color-primary-lighter);
  color: var(--color-text-primary);
}

.chat-msg-time {
  font-size: 11px;
  color: var(--color-text-placeholder);
  margin-top: 4px;
}

.chat-input-box {
  display: flex;
  gap: 10px;
  align-items: flex-start;
}

.chat-input-box .el-input {
  flex: 1;
}
</style>
