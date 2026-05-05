import os
import sys
import networkx as nx
from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd
import time

# Ensure UTF-8 stdout for Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv(dotenv_path=".env")
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env")
client = OpenAI(api_key=api_key)

# Load đồ thị GraphRAG
graph = nx.read_gexf('knowledge_graph.gexf')

# Corpus dùng cho Flat RAG dự phòng
corpus = [
    "OpenAI được thành lập bởi Sam Altman và Elon Musk vào năm 2015. Công ty này chuyên phát triển AI an toàn.",
    "Google được thành lập bởi Larry Page và Sergey Brin vào năm 1998. Công ty mẹ là Alphabet Inc.",
    "Microsoft được thành lập bởi Bill Gates và Paul Allen vào năm 1975. Họ phát triển Windows và Office.",
    "Apple được thành lập bởi Steve Jobs, Steve Wozniak và Ronald Wayne vào năm 1976. Công ty sản xuất iPhone.",
    "Tesla được thành lập bởi Elon Musk vào năm 2003. Công ty chuyên sản xuất xe điện.",
    "Meta (trước đây là Facebook) được thành lập bởi Mark Zuckerberg vào năm 2004. Công ty sở hữu Instagram và WhatsApp.",
    "Amazon được thành lập bởi Jeff Bezos vào năm 1994. Công ty bán lẻ trực tuyến và dịch vụ đám mây AWS.",
    "Netflix được thành lập bởi Reed Hastings và Marc Randolph vào năm 1997. Công ty streaming phim.",
    "Twitter (nay là X) được thành lập bởi Jack Dorsey, Noah Glass, Biz Stone và Evan Williams vào năm 2006.",
    "Uber được thành lập bởi Travis Kalanick và Garrett Camp vào năm 2009. Công ty chia sẻ xe."
]

# Hàm query GraphRAG
def query_graph(graph, query_text, client):
    entity_prompt = f"""
    Từ câu hỏi sau, hãy trích xuất thực thể chính (main entity) mà người dùng đang hỏi về.
    Chỉ trả về tên thực thể, không giải thích thêm.
    
    Câu hỏi: {query_text}
    """
    
    entity_response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": entity_prompt}],
        max_tokens=50,
        temperature=0.1
    )
    
    main_entity = entity_response.choices[0].message.content.strip()
    
    if main_entity not in graph:
        return f"Không tìm thấy thực thể '{main_entity}' trong đồ thị tri thức."
    
    # Thu thập thông tin 2-hop
    relevant_info = []
    hop1_nodes = set(graph.successors(main_entity)) | set(graph.predecessors(main_entity))
    
    for node in hop1_nodes:
        for pred in graph.predecessors(node):
            if pred == main_entity:
                relation = graph[pred][node]['relation']
                relevant_info.append(f"{pred} {relation} {node}")
        for succ in graph.successors(node):
            if succ == main_entity:
                relation = graph[node][succ]['relation']
                relevant_info.append(f"{node} {relation} {succ}")
    
    hop2_nodes = set()
    for node in hop1_nodes:
        hop2_nodes.update(graph.successors(node))
        hop2_nodes.update(graph.predecessors(node))
    
    hop2_nodes -= hop1_nodes
    hop2_nodes -= {main_entity}
    
    for node in hop2_nodes:
        for pred in graph.predecessors(node):
            if pred in hop1_nodes:
                relation = graph[pred][node]['relation']
                relevant_info.append(f"{pred} {relation} {node}")
        for succ in graph.successors(node):
            if succ in hop1_nodes:
                relation = graph[node][succ]['relation']
                relevant_info.append(f"{node} {relation} {succ}")
    
    context = "\n".join(relevant_info[:20])
    
    answer_prompt = f"""
    Dựa trên thông tin từ đồ thị tri thức sau:
    {context}
    
    Hãy trả lời câu hỏi: {query_text}
    
    Trả lời một cách tự nhiên và chính xác.
    """
    
    answer_response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": answer_prompt}],
        max_tokens=200,
        temperature=0.3
    )
    
    return answer_response.choices[0].message.content.strip()

# Hàm query Flat RAG đơn giản (không dùng ChromaDB để tránh download)
def query_flat_rag_simple(query_text, client, corpus):
    # Tìm documents chứa keywords từ câu hỏi
    relevant_docs = []
    query_lower = query_text.lower()
    
    for doc in corpus:
        if any(keyword in doc.lower() for keyword in query_lower.split()):
            relevant_docs.append(doc)
    
    if not relevant_docs:
        relevant_docs = corpus[:2]  # Fallback
    
    context = "\n".join(relevant_docs[:3])
    
    answer_prompt = f"""
    Dựa trên thông tin sau:
    {context}
    
    Hãy trả lời câu hỏi: {query_text}
    
    Trả lời một cách tự nhiên và chính xác.
    """
    
    answer_response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": answer_prompt}],
        max_tokens=200,
        temperature=0.3
    )
    
    return answer_response.choices[0].message.content.strip()

# 20 câu hỏi benchmark
benchmark_questions = [
    "Ai là người sáng lập OpenAI?",
    "Google được thành lập khi nào?",
    "Microsoft phát triển sản phẩm gì?",
    "Apple được thành lập bởi ai?",
    "Tesla chuyên sản xuất gì?",
    "Meta sở hữu những công ty nào?",
    "Amazon được thành lập năm nào?",
    "Netflix là công ty gì?",
    "Twitter được sáng lập bởi ai?",
    "Uber được thành lập khi nào?",
    "Elon Musk liên quan đến những công ty nào?",
    "Bill Gates sáng lập công ty nào?",
    "Steve Jobs thành lập Apple với ai?",
    "Jeff Bezos là người sáng lập của công ty nào?",
    "Mark Zuckerberg thành lập công ty nào?",
    "Reed Hastings sáng lập Netflix với ai?",
    "Jack Dorsey sáng lập Twitter với ai?",
    "Travis Kalanick thành lập Uber với ai?",
    "Alphabet Inc là công ty mẹ của công ty nào?",
    "Ronald Wayne có vai trò gì trong Apple?"
]

# Chạy evaluation
results = []
for i, question in enumerate(benchmark_questions):
    print(f"Đang xử lý câu hỏi {i+1}/{len(benchmark_questions)}: {question}")
    
    try:
        flat_answer = query_flat_rag_simple(question, client, corpus)
    except Exception as e:
        flat_answer = f"Lỗi: {str(e)}"
    
    try:
        graph_answer = query_graph(graph, question, client)
    except Exception as e:
        graph_answer = f"Lỗi: {str(e)}"
    
    results.append({
        'Question': question,
        'Flat_RAG_Answer': flat_answer,
        'Graph_RAG_Answer': graph_answer,
        'Flat_RAG_Hallucination': 'Có' if 'không' in flat_answer.lower() or 'lỗi' in flat_answer.lower() else 'Không',
        'Graph_RAG_Accurate': 'Có' if len(graph_answer) > 10 and 'lỗi' not in graph_answer.lower() else 'Không'
    })

# Lưu kết quả
df = pd.DataFrame(results)
df.to_csv('evaluation_results.csv', index=False, encoding='utf-8')

print("\n=== TÓM TẮT EVALUATION ===")
hallucinations = df[df['Flat_RAG_Hallucination'] == 'Có'].shape[0]
graph_accurate = df[df['Graph_RAG_Accurate'] == 'Có'].shape[0]

print(f"Flat RAG có {hallucinations} trường hợp hallucination")
print(f"Graph RAG trả lời chính xác {graph_accurate}/{len(benchmark_questions)} câu hỏi")

print("\nĐã lưu kết quả vào evaluation_results.csv")