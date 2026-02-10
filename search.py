# coding=utf-8
"""
查询脚本 —— 反复使用
连接 Elasticsearch，加载模型，进入交互式检索
"""
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

# ================= 配置区域（需与 index.py 保持一致）=================
ES_HOST = "http://localhost:9200"
INDEX_NAME = "my_rag_knowledge_base"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# ================= 初始化 =================
print("正在加载 Embedding 模型...")
embed_model = SentenceTransformer(MODEL_NAME)
es_client = Elasticsearch(ES_HOST)

def get_embedding(text):
    return embed_model.encode(text, normalize_embeddings=True).tolist()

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
        "_source": ["content", "source", "type"]
    }
    response = es_client.search(index=INDEX_NAME, body=knn_body)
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
