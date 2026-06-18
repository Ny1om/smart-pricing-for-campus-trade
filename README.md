# 校园二手交易系统 - 第一版 (MVP)

## 技术栈

- **前端**: Vue 3 + Element Plus + Axios + Vue Router
- **后端**: Spring Boot 3.2 + MyBatis-Plus + MySQL 8.0 + JWT

## 项目结构

```
├── campus-trade-backend/    # 后端 Spring Boot 项目
│   ├── src/                 # 源代码
│   ├── pom.xml              # Maven 依赖配置
│   ├── mvnw.cmd / mvnw      # Maven Wrapper（无需安装 Maven）
│   └── .mvn/                # Maven Wrapper 配置
├── campus-trade-frontend/   # 前端 Vue 3 项目
│   ├── src/                 # 源代码
│   ├── package.json         # npm 依赖配置
│   └── vite.config.js       # Vite 配置
├── database/
│   └── schema.sql           # 数据库初始化脚本
└── README.md
```

## 环境要求

| 依赖 | 版本要求 | 说明 |
|------|----------|------|
| JDK | 17+ | 后端编译运行 |
| Node.js | 16+ | 前端编译运行 |
| MySQL | 8.0+ | 数据库，需提前启动服务 |

> Maven 和 npm 依赖均通过 Wrapper/在线下载，无需单独安装。

## 编译与运行

### 1. 初始化数据库

在 MySQL 中执行 `database/schema.sql`：

```bash
mysql -u root -p --default-character-set=utf8mb4 < database/schema.sql
```

默认数据库名为 `campus_trade`。

### 2. 配置数据库连接（可选）

项目默认使用本地 MySQL，root 用户无密码直连。如果你的 MySQL 设置了密码，编辑 `campus-trade-backend/src/main/resources/application.yml`：

```yaml
spring:
  datasource:
    username: root       # 改成你的
    password:            # 填入你的密码（默认为空）
```

### 3. 启动后端

```bash
cd campus-trade-backend

# Windows
mvnw.cmd spring-boot:run

# Mac / Linux
./mvnw spring-boot:run
```

首次运行会自动下载 Maven 和项目依赖（约 2-3 分钟）。后端运行在 **http://localhost:8080**。

### 4. 启动前端

```bash
cd campus-trade-frontend
npm install
npm run dev
```

前端运行在 **http://localhost:3000**。

## 第一版功能清单

- 用户注册/登录（学号认证 + JWT Token）
- 首页商品浏览（分类筛选、关键词搜索、价格排序）
- 商品发布/编辑/删除
- 商品详情页（图片展示、卖家信息）
- 下单购买流程
- 我的订单（买家/卖家视角）
- 双方确认交易后可进行线上对话
- 交易完成后评价评分
- 用户信用分自动计算
- 个人信息管理（头像上传、密码修改）
- 管理员 — 分类管理

## API 接口概览

| 模块 | 方法 | 路径 | 说明 |
|------|------|------|------|
| 用户 | POST | /api/user/login | 登录 |
| 用户 | POST | /api/user/register | 注册 |
| 用户 | GET | /api/user/profile | 获取个人信息 |
| 商品 | POST | /api/goods/search | 搜索商品 |
| 商品 | GET | /api/goods/{id} | 商品详情 |
| 商品 | POST | /api/goods | 发布商品 |
| 订单 | POST | /api/order | 创建订单 |
| 评价 | POST | /api/review | 创建评价 |
| 分类 | GET | /api/category | 获取分类列表 |
