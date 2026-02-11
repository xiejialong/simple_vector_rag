# coding=utf-8
"""
查询脚本 —— 反复使用
连接 Elasticsearch，加载模型，进入交互式检索
"""
import json
import os
from datetime import datetime
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

# ================= 配置区域（需与 index.py 保持一致）=================
ES_HOST = "http://localhost:9200"
INDEX_NAME = "my_rag_knowledge_base"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
SAVE_DIR = "search_history"

# ================= 初始化 =================
print("正在加载 Embedding 模型...")
embed_model = SentenceTransformer(MODEL_NAME)
es_client = Elasticsearch(ES_HOST)

# 创建保存目录
os.makedirs(SAVE_DIR, exist_ok=True)

def get_embedding(text):
    return embed_model.encode(text, normalize_embeddings=True).tolist()

# ================= 保存查询和结果 =================

def save_search_results(query_text, results):
    """
    保存查询和检索结果
    """
    # 构建保存数据
    save_data = {
        "query": query_text,
        "timestamp": datetime.now().isoformat(),
        "results": []
    }
    
    # 处理检索结果
    for i, hit in enumerate(results):
        score = hit['_score']
        content = hit['_source']['content']
        source = hit['_source']['source']
        doc_type = hit['_source'].get('type', 'unknown')
        doc_id = hit['_source'].get('doc_id', '')
        doc_path = hit['_source'].get('doc_path', '')
        chunk_id = hit['_source'].get('chunk_id', '')
        page_id = hit['_source'].get('page_id', '')
        chunk_coordinate = hit['_source'].get('chunk_coordinate', {})
        page_width_height = hit['_source'].get('page_width_height', {})
        recall_source = hit['_source'].get('recall_source', 'vector')  # 默认为 vector

        # 构建结果项
        result_item = {
            "rank": i + 1,
            "score": score,
            "doc_id": doc_id,
            "doc_name": source,
            "doc_path": doc_path,
            "chunk_id": chunk_id,
            "chunk_content": content,
            "chunk_type": doc_type,
            "page_id": page_id,
            "chunk_coordinate": chunk_coordinate,
            "page_width_height": page_width_height,
            "recall_source": recall_source
        }
        save_data["results"].append(result_item)
    
    # 生成文件名
    filename = f"search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = os.path.join(SAVE_DIR, filename)
    
    # 保存为 JSON 文件
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n查询和结果已保存至: {filepath}")

# ================= 检索 =================

def hybrid_search(query_text, top_k=10):
    query_vector = get_embedding(query_text)
    knn_body = {
        "knn": {
            "field": "vector",
            "query_vector": query_vector,
            "k": top_k,
            "num_candidates": 100
        },
        "_source": ["content", "source", "type", "doc_id", "doc_path", "chunk_id", "page_id", "chunk_coordinate", "page_width_height"]
    }
    response = es_client.search(index=INDEX_NAME, body=knn_body)

    # 为每个结果添加 recall_source 标记（当前使用 knn，所以是 vector）
    for hit in response['hits']['hits']:
        hit['_source']['recall_source'] = 'vector'

    return response['hits']['hits']

# ================= 主流程 =================

if __name__ == "__main__":
    # 检查索引是否存在
    if not es_client.indices.exists(index=INDEX_NAME):
        print(f"索引 {INDEX_NAME} 不存在，请先运行 index.py 导入数据。")
        exit(1)

    count = es_client.count(index=INDEX_NAME)["count"]
    print(f"已连接 Elasticsearch，索引 {INDEX_NAME} 中共 {count} 条数据。")
    print("输入查询内容，输入 q 退出。\n")

    while True:
        user_query = input("查询: ")
        if user_query.strip().lower() == 'q':
            break
        if not user_query.strip():
            continue

        results = hybrid_search(user_query, top_k=10)

        print(f"\n检索结果 (Top {len(results)}):")
        for i, hit in enumerate(results):
            score = hit['_score']
            content = hit['_source']['content']
            source = hit['_source']['source']
            print(f"  [{i+1}] (Score: {score:.4f}) [{source}]")
            print(f"      {content[:150]}...")
            print()
        
        # 保存查询和结果
        save_search_results(user_query, results)
