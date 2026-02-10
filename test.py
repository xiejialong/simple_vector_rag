# coding=utf-8
import os
import json
import pandas as pd
import pymupdf4llm  # 核心库：将PDF视觉布局转换为结构化Markdown

from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from docx import Document as DocxDocument  # DOCX 解析

# ================= 配置区域 =================
ES_HOST = "http://localhost:9200"  # ES地址
INDEX_NAME = "my_rag_knowledge_base"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 嵌入模型
CHUNK_SIZE = 500  # 文本块大小

# ================= 1. 初始化组件 =================
print("⏳ 正在加载 Embedding 模型...")
embed_model = SentenceTransformer(MODEL_NAME)
es_client = Elasticsearch(ES_HOST)

def get_embedding(text):
    return embed_model.encode(text, normalize_embeddings=True).tolist()

# ================= 2. 核心：文档解析与结构化切分 =================

def parse_and_chunk_pdf(file_path):
    """
    模拟 RAGFlow 的 DeepDoc：
    使用 pymupdf4llm 进行布局分析，识别标题、表格，转化为 Markdown。
    然后使用 MarkdownHeaderTextSplitter 按结构切分。
    """
    print(f"📄 正在解析 PDF (视觉布局 -> Markdown): {file_path}")
    
    # 1. 转换为 Markdown (保留了视觉结构，如表格会变成 Markdown 表格)
    md_text = pymupdf4llm.to_markdown(file_path)
    
    # 2. 定义切分规则 (基于 Markdown 标题结构)
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    
    # 3. 执行切分
    splits = splitter.split_text(md_text)
    
    chunks = []
    for split in splits:
        # 将元数据(标题路径)合并回文本，保证上下文完整
        header_context = " > ".join([v for k, v in split.metadata.items()])
        content = f"【章节: {header_context}】\n{split.page_content}"
        chunks.append({
            "text": content,
            "source": os.path.basename(file_path),
            "type": "pdf_chunk"
        })
    return chunks

def parse_and_chunk_excel(file_path):
    """
    Excel 结构化解析：
    不仅是提取文本，而是将每一行数据与表头结合，形成独立的语义块。
    """
    print(f"📊 正在解析 Excel: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    engine = "xlrd" if ext == ".xls" else None
    df = pd.read_excel(file_path, engine=engine)
    
    # 将 NaN 填充为空字符串
    df = df.fillna("")
    
    chunks = []
    # 遍历每一行
    for index, row in df.iterrows():
        # 构建“键: 值”格式的语义文本
        row_content_list = [f"{col}: {str(val)}" for col, val in row.items() if str(val).strip()]
        row_text = " | ".join(row_content_list)
        
        chunks.append({
            "text": row_text,
            "source": os.path.basename(file_path),
            "type": "excel_row",
            "row_number": index + 1
        })
    return chunks

def parse_and_chunk_docx(file_path):
    """
    DOCX 结构化解析：
    识别标题样式 (Heading 1/2/3) 构建层次上下文，
    与 PDF 切分保持一致的 【章节: H1 > H2 > H3】 格式。
    """
    print(f"📝 正在解析 DOCX: {file_path}")
    doc = DocxDocument(file_path)

    # 收集段落及其样式
    heading_map = {
        'Heading 1': 1, 'Heading 2': 2, 'Heading 3': 3,
        'heading 1': 1, 'heading 2': 2, 'heading 3': 3,
    }

    # 检查是否存在任何标题
    has_headings = any(
        p.style and p.style.name in heading_map
        for p in doc.paragraphs
    )

    chunks = []
    source_name = os.path.basename(file_path)

    if has_headings:
        # 按标题层次切分
        current_headers = {}  # {1: "...", 2: "...", 3: "..."}
        current_body_lines = []

        def flush_chunk():
            if not current_body_lines:
                return
            body = "\n".join(current_body_lines).strip()
            if not body:
                return
            header_parts = []
            for level in sorted(current_headers.keys()):
                if current_headers[level]:
                    header_parts.append(current_headers[level])
            if header_parts:
                content = f"【章节: {' > '.join(header_parts)}】\n{body}"
            else:
                content = body
            chunks.append({
                "text": content,
                "source": source_name,
                "type": "docx_chunk"
            })

        for para in doc.paragraphs:
            style_name = para.style.name if para.style else ""
            text = para.text.strip()
            if not text:
                continue

            if style_name in heading_map:
                # 遇到新标题，先保存之前的块
                flush_chunk()
                current_body_lines = []

                level = heading_map[style_name]
                current_headers[level] = text
                # 清除更深层级的标题
                for deeper in list(current_headers.keys()):
                    if deeper > level:
                        del current_headers[deeper]
            else:
                current_body_lines.append(text)

        # 最后一个块
        flush_chunk()
    else:
        # 无标题结构，整体作为文本后续由 chunk splitting 处理
        full_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        if full_text:
            chunks.append({
                "text": full_text,
                "source": source_name,
                "type": "docx_chunk"
            })

    return chunks

# ================= 文档自动扫描 =================

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "三所&投资者适当性&账户管理")

def scan_documents(root_dir):
    """递归扫描目录，按扩展名分类收集文档文件"""
    ext_type_map = {
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.xlsx': 'excel',
        '.xls': 'excel',
    }
    documents = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in ext_type_map:
                documents.append({
                    "path": os.path.join(dirpath, fname),
                    "type": ext_type_map[ext]
                })
    return documents

# ================= 大块切分保护 =================

chunk_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "；", " ", ""]
)

def split_oversized_chunks(chunks):
    """对超过 CHUNK_SIZE 的文本块进行二次切分"""
    result = []
    for chunk in chunks:
        text = chunk["text"]
        if len(text) > CHUNK_SIZE:
            sub_texts = chunk_splitter.split_text(text)
            for sub in sub_texts:
                result.append({
                    "text": sub,
                    "source": chunk["source"],
                    "type": chunk["type"]
                })
        else:
            result.append(chunk)
    return result

# ================= 3. Elasticsearch 索引管理 =================

def init_es_index():
    """创建支持混合检索的索引 (Dense Vector + Keyword)"""
    if es_client.indices.exists(index=INDEX_NAME):
        print(f"⚠️ 索引 {INDEX_NAME} 已存在，跳过创建。")
        return

    mapping = {
        "mappings": {
            "properties": {
                "content": {"type": "text", "analyzer": "ik_max_word"}, # 关键词检索字段 (需安装 IK 分词器，如果没有则改用 standard)
                "vector": {
                    "type": "dense_vector",
                    "dims": 512,  # BGE-small-zh 的维度是 512，如果是 base/large 需改为 768/1024
                    "index": True,
                    "similarity": "cosine"
                },
                "source": {"type": "keyword"},
                "type": {"type": "keyword"}
            }
        }
    }
    
    # 如果没有安装 IK 分词器，回退到 standard
    try:
        es_client.indices.create(index=INDEX_NAME, body=mapping)
    except Exception as e:
        print("尝试创建索引失败，可能是 analyzer 问题，尝试使用 standard 分析器...")
        mapping["mappings"]["properties"]["content"]["analyzer"] = "standard"
        es_client.indices.create(index=INDEX_NAME, body=mapping)
    
    print(f"✅ 索引 {INDEX_NAME} 创建成功！")

def index_documents(chunks):
    """批量存入 ES"""
    print(f"🚀 开始存入 {len(chunks)} 个片段到 Elasticsearch...")
    actions = []
    for i, chunk in enumerate(chunks):
        # 向量化
        vector = get_embedding(chunk["text"])
        
        doc = {
            "content": chunk["text"],
            "vector": vector,
            "source": chunk["source"],
            "type": chunk["type"]
        }
        es_client.index(index=INDEX_NAME, document=doc)
        
        if (i + 1) % 10 == 0:
            print(f"   已处理 {i + 1}/{len(chunks)}")
    print("✅ 索引完成！")

# ================= 4. 混合检索 (Hybrid Search) =================

def hybrid_search(query_text, top_k=10):
    """
    模拟 RAGFlow 的混合检索：
    同时进行 向量检索 (KNN) 和 关键词检索 (Match)，这里使用简单的加权策略。
    """
    query_vector = get_embedding(query_text)
    
    # Elasticsearch 的 Hybrid Query DSL
    # 这里使用 script_score 将向量得分和 BM25 得分结合，或者直接使用 knn 参数
    search_body = {
        "size": top_k,
        "query": {
            "script_score": {
                "query": {
                    "bool": {
                        "should": [
                            {"match": {"content": query_text}}  # 关键词匹配
                        ]
                    }
                },
                "script": {
                    # 简单公式：向量相似度 + 0.1 * BM25分数 (归一化需要更复杂逻辑，这里简化)
                    "source": "cosineSimilarity(params.query_vector, 'vector') + 1.0",
                    "params": {"query_vector": query_vector}
                }
            }
        },
        "_source": ["content", "source", "type"]
    }
    
    # 注意：ES 8.x 推荐使用 kNN search API，为了兼容性这里演示 script_score
    # 如果是 ES 8+，推荐使用以下 query 结构：
    knn_body = {
        "knn": {
            "field": "vector",
            "query_vector": query_vector,
            "k": top_k,
            "num_candidates": 100
        },
        "_source": ["content", "source", "type"]
    }

    response = es_client.search(index=INDEX_NAME, body=knn_body) # 这里优先使用 KNN 检索
    return response['hits']['hits']

# ================= 主程序入口 =================
if __name__ == "__main__":
    # 0. 初始化
    init_es_index()

    # 1. 自动扫描数据目录
    if os.path.isdir(DATA_DIR):
        documents_to_process = scan_documents(DATA_DIR)
    else:
        print(f"⚠️ 数据目录不存在: {DATA_DIR}")
        documents_to_process = []

    # 统计汇总
    from collections import Counter
    type_counts = Counter(d["type"] for d in documents_to_process)
    print(f"\n📂 扫描到 {len(documents_to_process)} 个文档文件:")
    for t, c in type_counts.items():
        print(f"   {t}: {c} 个")

    all_chunks = []
    failed_files = []

    # 文档处理
    for i, doc in enumerate(documents_to_process):
        print(f"\n--- [{i+1}/{len(documents_to_process)}] ---")
        try:
            if doc["type"] == "pdf":
                chunks = parse_and_chunk_pdf(doc["path"])
            elif doc["type"] == "docx":
                chunks = parse_and_chunk_docx(doc["path"])
            elif doc["type"] == "excel":
                chunks = parse_and_chunk_excel(doc["path"])
            else:
                continue
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"❌ 处理失败: {doc['path']}\n   错误: {e}")
            failed_files.append({"path": doc["path"], "error": str(e)})

    # 大块切分保护
    all_chunks = split_oversized_chunks(all_chunks)

    print(f"\n📊 切分汇总: 共生成 {len(all_chunks)} 个文本块")
    if failed_files:
        print(f"⚠️ {len(failed_files)} 个文件处理失败:")
        for f in failed_files:
            print(f"   - {os.path.basename(f['path'])}: {f['error']}")

    # 2. 存入数据库
    if all_chunks:
        index_documents(all_chunks)
    else:
        print("⚠️ 没有生成任何文本块，跳过索引。")

    # 3. 交互式检索
    while True:
        user_query = input("\n🔎 请输入查询 (输入 q 退出): ")
        if user_query.lower() == 'q':
            break

        results = hybrid_search(user_query, top_k=10)

        print(f"\n🏆 检索结果 (Top {len(results)}):")
        for i, hit in enumerate(results):
            score = hit['_score']
            content = hit['_source']['content']
            source = hit['_source']['source']
            print(f"[{i+1}] (Score: {score:.4f}) [{source}]")
            print(f"    {content[:100]}...") # 只显示前100字
            print("-" * 50)