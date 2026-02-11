# Simple Dense RAG 项目

一个简单的基于密集向量检索的 RAG (Retrieval-Augmented Generation) 系统，用于文档知识库的构建和查询。

## 项目结构
- `index.py` - 数据索引脚本，用于扫描文档、解析切分、向量化并写入 Elasticsearch
- `search.py` - 查询脚本，用于连接 Elasticsearch 并提供交互式检索功能
- `三所&投资者适当性&账户管理/` - 存放待索引文档的目录

## 环境要求
- Python 3.7+
- Elasticsearch 7.10+（推荐 8.x）
- 依赖包：
  - elasticsearch
  - sentence-transformers
  - pymupdf4llm
  - pandas
  - python-docx
  - langchain-text-splitters

## 安装依赖
```bash
pip install elasticsearch sentence-transformers pymupdf4llm pandas python-docx langchain-text-splitters
```

## 启动 Elasticsearch 服务
### Windows 系统
1. 下载地址：[https://www.elastic.co/downloads/elasticsearch](https://www.elastic.co/downloads/elasticsearch)
2. 在安装目录下的 bin 文件夹中运行 `elasticsearch.bat`
3. 浏览器访问 http://127.0.0.1:9200 查看是否出现 JSON 格式的信息，有则成功
4. 浏览器访问 http://127.0.0.1:9200/_cat/indices 查看知识库索引状态

## 数据索引（index.py）

### 功能说明
- 扫描指定目录下的文档文件（支持 PDF、Excel、DOCX 格式）
- 解析文档内容并进行智能切分
- 使用 BAAI/bge-small-zh-v1.5 模型对文本块进行向量化
- 将文本块和向量写入 Elasticsearch 索引

### 配置参数
- `ES_HOST` - Elasticsearch 服务地址
- `INDEX_NAME` - 索引名称
- `MODEL_NAME` - 嵌入模型名称
- `CHUNK_SIZE` - 文本块大小
- `DATA_DIR` - 文档目录路径

### 使用方法
```bash
python index.py
```

### 执行流程
1. 加载嵌入模型
2. 初始化 Elasticsearch 客户端
3. 删除并重建索引
4. 扫描文档目录
5. 解析并切分文档
6. 对超大文本块进行二次切分
7. 向量化并写入 Elasticsearch

## 数据检索（search.py）

### 功能说明
- 连接 Elasticsearch 索引
- 提供交互式查询界面
- 使用向量相似度搜索（k-NN）查找相关文档
- 展示检索结果及其相似度评分

### 配置参数
- `ES_HOST` - Elasticsearch 服务地址（需与 index.py 保持一致）
- `INDEX_NAME` - 索引名称（需与 index.py 保持一致）
- `MODEL_NAME` - 嵌入模型名称（需与 index.py 保持一致）

### 使用方法
```bash
python search.py
```

### 交互说明
1. 输入查询内容，按 Enter 键进行检索
2. 系统会返回 Top 10 个相关结果，包括相似度评分和来源
3. 输入 `q` 退出程序

## 配置说明
- 两个脚本中的配置参数必须保持一致，特别是 `ES_HOST`、`INDEX_NAME` 和 `MODEL_NAME`
- 如需更改模型，确保新模型的向量维度与 Elasticsearch 映射中的 `dims` 参数匹配
- 如需调整检索效果，可以修改 `CHUNK_SIZE` 和 `top_k` 参数

## 注意事项
- 首次运行时，`index.py` 会删除并重建索引，确保数据的一致性
- 文档解析过程中可能会遇到格式复杂的文件，会在控制台显示失败信息
- 建议在运行前确保 Elasticsearch 服务已正常启动
- 对于大型文档集合，索引过程可能需要较长时间，请耐心等待

## 查看索引状态
浏览器访问 http://127.0.0.1:9200/_cat/indices 查看所有索引状态
浏览器访问 http://127.0.0.1:9200/my_rag_knowledge_base/_count 查看具体索引的文档数量