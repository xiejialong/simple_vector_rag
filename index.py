# coding=utf-8
"""
数据索引脚本 —— 只需运行一次
扫描文档目录 -> 解析切片 -> 向量化 -> 写入 Elasticsearch
"""
import os
import pandas as pd
import pymupdf4llm
from docx import Document as DocxDocument
from collections import Counter
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# ================= 配置区域 =================
ES_HOST = "http://localhost:9200"
INDEX_NAME = "my_rag_knowledge_base"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
CHUNK_SIZE = 500
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "三所&投资者适当性&账户管理")

# ================= 初始化组件 =================
print("正在加载 Embedding 模型...")
embed_model = SentenceTransformer(MODEL_NAME)
es_client = Elasticsearch(ES_HOST)

def get_embedding(text):
    return embed_model.encode(text, normalize_embeddings=True).tolist()

# ================= 文档解析函数 =================

def parse_and_chunk_pdf(file_path):
    print(f"  [PDF] {os.path.basename(file_path)}")
    md_text = pymupdf4llm.to_markdown(file_path)
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    splits = splitter.split_text(md_text)
    chunks = []
    for split in splits:
        header_context = " > ".join([v for k, v in split.metadata.items()])
        content = f"【章节: {header_context}】\n{split.page_content}"
        chunks.append({
            "text": content,
            "source": os.path.basename(file_path),
            "type": "pdf_chunk"
        })
    return chunks

def parse_and_chunk_excel(file_path):
    print(f"  [Excel] {os.path.basename(file_path)}")
    ext = os.path.splitext(file_path)[1].lower()
    engine = "xlrd" if ext == ".xls" else None
    df = pd.read_excel(file_path, engine=engine)
    df = df.fillna("")
    chunks = []
    for index, row in df.iterrows():
        row_content_list = [f"{col}: {str(val)}" for col, val in row.items() if str(val).strip()]
        row_text = " | ".join(row_content_list)
        chunks.append({
            "text": row_text,
            "source": os.path.basename(file_path),
            "type": "excel_row",
        })
    return chunks

def parse_and_chunk_docx(file_path):
    print(f"  [DOCX] {os.path.basename(file_path)}")
    doc = DocxDocument(file_path)
    heading_map = {
        'Heading 1': 1, 'Heading 2': 2, 'Heading 3': 3,
        'heading 1': 1, 'heading 2': 2, 'heading 3': 3,
    }
    has_headings = any(
        p.style and p.style.name in heading_map
        for p in doc.paragraphs
    )
    chunks = []
    source_name = os.path.basename(file_path)

    if has_headings:
        current_headers = {}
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
            chunks.append({"text": content, "source": source_name, "type": "docx_chunk"})

        for para in doc.paragraphs:
            style_name = para.style.name if para.style else ""
            text = para.text.strip()
            if not text:
                continue
            if style_name in heading_map:
                flush_chunk()
                current_body_lines = []
                level = heading_map[style_name]
                current_headers[level] = text
                for deeper in list(current_headers.keys()):
                    if deeper > level:
                        del current_headers[deeper]
            else:
                current_body_lines.append(text)
        flush_chunk()
    else:
        full_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        if full_text:
            chunks.append({"text": full_text, "source": source_name, "type": "docx_chunk"})
    return chunks

# ================= 文档扫描 =================

def scan_documents(root_dir):
    ext_type_map = {'.pdf': 'pdf', '.docx': 'docx', '.xlsx': 'excel', '.xls': 'excel'}
    documents = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in ext_type_map:
                documents.append({"path": os.path.join(dirpath, fname), "type": ext_type_map[ext]})
    return documents

# ================= 大块切分保护 =================

chunk_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=50,
    separators=["\n\n", "\n", "。", "；", " ", ""]
)

def split_oversized_chunks(chunks):
    result = []
    for chunk in chunks:
        text = chunk["text"]
        if len(text) > CHUNK_SIZE:
            for sub in chunk_splitter.split_text(text):
                result.append({"text": sub, "source": chunk["source"], "type": chunk["type"]})
        else:
            result.append(chunk)
    return result

# ================= ES 索引管理 =================

def init_es_index():
    if es_client.indices.exists(index=INDEX_NAME):
        print(f"索引 {INDEX_NAME} 已存在，将删除并重建...")
        es_client.indices.delete(index=INDEX_NAME)

    mapping = {
        "mappings": {
            "properties": {
                "content": {"type": "text", "analyzer": "ik_max_word"},
                "vector": {"type": "dense_vector", "dims": 512, "index": True, "similarity": "cosine"},
                "source": {"type": "keyword"},
                "type": {"type": "keyword"}
            }
        }
    }
    try:
        es_client.indices.create(index=INDEX_NAME, body=mapping)
    except Exception:
        print("IK 分词器不可用，回退到 standard 分析器...")
        mapping["mappings"]["properties"]["content"]["analyzer"] = "standard"
        es_client.indices.create(index=INDEX_NAME, body=mapping)
    print(f"索引 {INDEX_NAME} 创建成功！")

def index_documents(chunks):
    total = len(chunks)
    print(f"开始写入 {total} 个片段到 Elasticsearch...")
    for i, chunk in enumerate(chunks):
        vector = get_embedding(chunk["text"])
        doc = {
            "content": chunk["text"],
            "vector": vector,
            "source": chunk["source"],
            "type": chunk["type"]
        }
        es_client.index(index=INDEX_NAME, document=doc)
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i + 1}/{total}")
    print(f"索引完成！共写入 {total} 条。")

# ================= 主流程 =================

if __name__ == "__main__":
    # 1. 创建索引
    init_es_index()

    # 2. 扫描文档
    if not os.path.isdir(DATA_DIR):
        print(f"数据目录不存在: {DATA_DIR}")
        exit(1)

    documents = scan_documents(DATA_DIR)
    type_counts = Counter(d["type"] for d in documents)
    print(f"\n扫描到 {len(documents)} 个文档:")
    for t, c in type_counts.items():
        print(f"  {t}: {c} 个")

    # 3. 解析切片
    all_chunks = []
    failed_files = []
    for i, doc in enumerate(documents):
        print(f"\n[{i+1}/{len(documents)}]")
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
            print(f"  处理失败: {e}")
            failed_files.append({"path": doc["path"], "error": str(e)})

    # 4. 大块切分
    all_chunks = split_oversized_chunks(all_chunks)

    print(f"\n切分汇总: 共 {len(all_chunks)} 个文本块")
    if failed_files:
        print(f"{len(failed_files)} 个文件处理失败:")
        for f in failed_files:
            print(f"  - {os.path.basename(f['path'])}: {f['error']}")

    # 5. 写入 ES
    if all_chunks:
        index_documents(all_chunks)
    else:
        print("没有生成任何文本块。")

# 浏览器用http://127.0.0.1:9200/_cat/indices查看索引状态