import os
import sys
import networkx as nx
import matplotlib.pyplot as plt
from openai import OpenAI
from dotenv import load_dotenv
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

# Sample Tech Company Corpus (sử dụng dữ liệu ví dụ vì repo không có file corpus thực tế)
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

def extract_triples(text):
    """Sử dụng LLM để trích xuất triples từ văn bản"""
    prompt = f"""
    Từ văn bản sau, hãy trích xuất các thực thể (entities) và quan hệ (relations) dưới dạng triples (subject, predicate, object).
    Mỗi triple phải ở định dạng: (Thực thể, Quan hệ, Thực thể/Giá trị)

    Văn bản: {text}

    Ví dụ output:
    (OpenAI, FOUNDED_BY, Sam Altman)
    (OpenAI, FOUNDED_BY, Elon Musk)
    (OpenAI, FOUNDED_IN, 2015)

    Chỉ trả về các triples, mỗi dòng một triple, không có giải thích thêm.
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.3
    )

    triples_text = response.choices[0].message.content.strip()
    triples = []
    for line in triples_text.split('\n'):
        line = line.strip()
        if line and line.startswith('(') and line.endswith(')'):
            # Parse triple
            try:
                content = line[1:-1]  # Remove parentheses
                parts = [p.strip() for p in content.split(',')]
                if len(parts) == 3:
                    triples.append((parts[0], parts[1], parts[2]))
            except:
                continue
    return triples

# Bước 1: Indexing - Trích xuất triples từ toàn bộ corpus
all_triples = []
for i, text in enumerate(corpus):
    triples = extract_triples(text)
    all_triples.extend(triples)
    print(f"Đã trích xuất từ văn bản {i+1}/{len(corpus)}: {len(triples)} triples")
    time.sleep(1)  # Delay 1 giây giữa các request

print(f"\nTổng số triples: {len(all_triples)}")

# Lưu triples vào file
with open('triples.txt', 'w', encoding='utf-8') as f:
    for triple in all_triples:
        f.write(f"{triple[0]}, {triple[1]}, {triple[2]}\n")

print("Đã lưu triples vào file triples.txt")

# Bước 2: Construction - Xây dựng đồ thị từ triples
def build_graph_from_triples(triples):
    G = nx.DiGraph()  # Đồ thị có hướng
    
    for subject, predicate, obj in triples:
        # Thêm nodes
        G.add_node(subject, label=subject)
        G.add_node(obj, label=obj)
        # Thêm edge với predicate làm thuộc tính
        G.add_edge(subject, obj, relation=predicate)
    
    return G

# Đọc triples từ file và xây dựng đồ thị
triples = []
with open('triples.txt', 'r', encoding='utf-8') as f:
    for line in f:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3:
            triples.append((parts[0], parts[1], parts[2]))

graph = build_graph_from_triples(triples)
print(f"Đồ thị có {graph.number_of_nodes()} nodes và {graph.number_of_edges()} edges")

# Lưu đồ thị để visualize
nx.write_gexf(graph, "knowledge_graph.gexf")
print("Đã lưu đồ thị vào file knowledge_graph.gexf")

# Visualize đồ thị
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(graph, k=2, iterations=50)
nx.draw(graph, pos, with_labels=True, node_color='lightblue', 
        node_size=2000, font_size=10, font_weight='bold', 
        arrows=True, arrowsize=20)
edge_labels = nx.get_edge_attributes(graph, 'relation')
nx.draw_networkx_edge_labels(graph, pos, edge_labels, font_size=8)
plt.title("Knowledge Graph from Tech Company Corpus")
plt.axis('off')
plt.tight_layout()
plt.savefig('knowledge_graph.png', dpi=300, bbox_inches='tight')
plt.close()
print("Đã lưu visualization đồ thị vào knowledge_graph.png")

# Bước 3: Querying - Hàm xử lý truy vấn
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