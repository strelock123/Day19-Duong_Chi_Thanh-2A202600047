import os
import networkx as nx
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv(dotenv_path=".env")
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Load đồ thị
graph = nx.read_gexf('knowledge_graph.gexf')
print(f"Đồ thị loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

# Hàm query
def query_graph(graph, query_text, client):
    """Xử lý truy vấn bằng GraphRAG logic"""
    
    # Bước 3.1: Trích xuất thực thể chính từ câu hỏi
    entity_prompt = f"""
    Từ câu hỏi sau, hãy trích xuất thực thể chính (main entity) mà người dùng đang hỏi về.
    Chỉ trả về tên thực thể, không giải thích thêm.
    
    Câu hỏi: {query_text}
    
    Ví dụ: Nếu câu hỏi là "Ai là người sáng lập Google?", trả về "Google"
    """
    
    entity_response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": entity_prompt}],
        max_tokens=50,
        temperature=0.1
    )
    
    main_entity = entity_response.choices[0].message.content.strip()
    print(f"Thực thể chính trích xuất: {main_entity}")
    
    # Bước 3.2: Tìm node tương ứng và duyệt 2-hop
    if main_entity not in graph:
        return f"Không tìm thấy thực thể '{main_entity}' trong đồ thị tri thức."
    
    # Thu thập thông tin trong phạm vi 2-hop
    relevant_info = []
    
    # Hop 1: Các node trực tiếp kết nối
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
    
    # Hop 2: Các node kết nối với hop1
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
    
    # Bước 3.3: Gộp thông tin thành textualization và gửi cho LLM
    context = "\n".join(relevant_info[:20])  # Giới hạn để tránh quá dài
    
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

# Test hàm query
test_queries = [
    "Ai là người sáng lập OpenAI?",
    "Google được thành lập khi nào?",
    "Microsoft phát triển sản phẩm gì?"
]

print("\n=== KẾT QUẢ TRUY VẤN ===")
for query in test_queries:
    print(f"\nCâu hỏi: {query}")
    try:
        answer = query_graph(graph, query, client)
        print(f"Trả lời: {answer}")
    except Exception as e:
        print(f"Lỗi: {str(e)}")