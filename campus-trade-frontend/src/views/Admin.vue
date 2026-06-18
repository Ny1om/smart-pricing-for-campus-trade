<template>
  <div class="container" v-loading="loading">
    <div class="admin-header">
      <h2 class="page-title">🛠️ 管理后台</h2>
    </div>

    <el-tabs v-model="activeTab" class="admin-tabs">
      <el-tab-pane label="分类管理" name="category">
        <div class="admin-section">
          <div class="section-header">
            <h3>商品分类管理</h3>
            <p>管理平台上的商品分类，最多添加20个分类</p>
          </div>

          <div class="add-category">
            <el-input
              v-model="newCatName"
              placeholder="输入新分类名称..."
              size="large"
              style="width: 280px;"
              @keyup.enter="handleAddCategory"
              clearable
            />
            <el-button type="primary" size="large" @click="handleAddCategory" round class="add-btn">
              <el-icon><Plus /></el-icon> 添加分类
            </el-button>
          </div>

          <el-table :data="categories" stripe class="category-table">
            <el-table-column prop="id" label="ID" width="80" align="center" />
            <el-table-column prop="name" label="分类名称">
              <template #default="{ row }">
                <span class="cat-name-cell">
                  <span class="cat-icon">{{ getCatIcon(row.name) }}</span>
                  {{ row.name }}
                </span>
              </template>
            </el-table-column>
            <el-table-column label="操作" width="200" align="center">
              <template #default="{ row }">
                <el-button size="small" @click="showEdit(row)" round>
                  <el-icon><Edit /></el-icon> 编辑
                </el-button>
                <el-button size="small" type="danger" @click="handleDeleteCategory(row)" round plain>
                  <el-icon><Delete /></el-icon>
                </el-button>
              </template>
            </el-table-column>
          </el-table>

          <!-- 编辑弹窗 -->
          <el-dialog v-model="editVisible" title="✏️ 编辑分类" width="420px" center>
            <el-input v-model="editCatName" size="large" placeholder="分类名称" />
            <template #footer>
              <el-button @click="editVisible = false" round>取消</el-button>
              <el-button type="primary" @click="handleEditCategory" round>确认修改</el-button>
            </template>
          </el-dialog>
        </div>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Edit, Delete } from '@element-plus/icons-vue'
import { getCategories, addCategory, updateCategory, deleteCategory } from '../api/category'

const activeTab = ref('category')
const categories = ref([])
const newCatName = ref('')
const editVisible = ref(false)
const editingId = ref(null)
const editCatName = ref('')
const loading = ref(false)

function getCatIcon(name) {
  const map = {
    '数码': '📱', '电子': '💻', '图书': '📚', '教材': '📖',
    '生活': '🏠', '服饰': '👔', '运动': '⚽', '美妆': '💄',
    '食品': '🍔', '文具': '✏️', '电器': '🔌', '乐器': '🎸',
    '游戏': '🎮', '手机': '📱', '电脑': '💻', '耳机': '🎧'
  }
  for (const [key, emoji] of Object.entries(map)) {
    if (name.includes(key)) return emoji
  }
  return '📦'
}

async function loadCategories() {
  loading.value = true
  try {
    categories.value = (await getCategories()) || []
  } catch {/* handled */} finally {
    loading.value = false
  }
}

async function handleAddCategory() {
  if (!newCatName.value.trim()) {
    ElMessage.warning('请输入分类名称')
    return
  }
  try {
    await addCategory(newCatName.value.trim())
    ElMessage.success('添加成功 ✅')
    newCatName.value = ''
    loadCategories()
  } catch {/* handled */}
}

function showEdit(row) {
  editingId.value = row.id
  editCatName.value = row.name
  editVisible.value = true
}

async function handleEditCategory() {
  try {
    await updateCategory(editingId.value, editCatName.value)
    ElMessage.success('修改成功 ✅')
    editVisible.value = false
    loadCategories()
  } catch {/* handled */}
}

async function handleDeleteCategory(row) {
  const res = await ElMessageBox.confirm(
    `确认删除分类「${row.name}」？`,
    '提示',
    { confirmButtonText: '确认删除', cancelButtonText: '取消', type: 'warning' }
  ).catch(() => false)
  if (!res) return
  try {
    await deleteCategory(row.id)
    ElMessage.success('已删除')
    loadCategories()
  } catch {/* handled */}
}

onMounted(loadCategories)
</script>

<style scoped>
.admin-header {
  margin-bottom: 4px;
}

.admin-tabs {
  background: #fff;
  border-radius: var(--radius-md);
  padding: 8px 20px 0;
  box-shadow: var(--shadow-sm);
}

.admin-section {
  background: #fff;
  padding: 24px 0;
}

.section-header {
  margin-bottom: 20px;
}

.section-header h3 {
  font-size: 17px;
  font-weight: 600;
  color: var(--color-text-primary);
  margin-bottom: 4px;
}

.section-header p {
  font-size: 13px;
  color: var(--color-text-secondary);
}

.add-category {
  display: flex;
  gap: 12px;
  margin-bottom: 20px;
}

.add-btn {
  background: linear-gradient(135deg, #FF9500, #FF6B35) !important;
  border: none !important;
  font-weight: 600;
}

.cat-name-cell {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 14px;
  font-weight: 500;
}

.cat-icon {
  font-size: 18px;
}

.category-table {
  border-radius: var(--radius-sm);
  overflow: hidden;
}
</style>
