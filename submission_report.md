# Submission Report for LAB DAY 19

## Completed steps

1. Environment setup
   - Installed required Python packages: `networkx`, `matplotlib`, `neo4j`, `openai`, `pandas`, `langchain`, `langchain-openai`.
   - Added `python-dotenv` support to load `OPENAI_API_KEY` from `.env`.

2. Indexing (Entity + Relation Extraction)
   - Implemented `graphrag_pipeline.py` to extract triples from a sample Tech Company Corpus using OpenAI.
   - Saved extracted triples to `triples.txt`.

3. Graph construction
   - Built a directed knowledge graph with `networkx` from the extracted triples.
   - Saved graph files:
     - `knowledge_graph.gexf`
     - `knowledge_graph.png`

4. Querying
   - Added GraphRAG query logic in `graphrag_pipeline.py` and `query_test.py`.
   - The query pipeline extracts the main entity, traverses the graph up to 2 hops, and uses the graph context to answer questions.

5. Evaluation
   - Created `evaluation.py` to compare Flat RAG vs Graph RAG.
   - Used a simple keyword retrieval strategy for Flat RAG to avoid external embedding model downloads.
   - Generated `evaluation_results.csv` with 20 benchmark questions.

## Files for submission

- `graphrag_pipeline.py`
- `evaluation.py`
- `query_test.py`
- `triples.txt`
- `knowledge_graph.gexf`
- `knowledge_graph.png`
- `evaluation_results.csv`
- `submission_report.md`

## Phân tích ngắn gọn về chi phí (Token usage, time) khi xây dựng đồ thị

### Token Usage
- **Indexing Phase**: Xử lý 10 văn bản từ corpus, mỗi văn bản tạo khoảng 4-5 triples. Mỗi lần gọi API OpenAI (GPT-3.5-turbo) sử dụng khoảng 300-500 tokens input và 100-200 tokens output. Tổng cộng: 10 calls × 400 tokens ≈ 4,000 tokens.
- **Querying & Evaluation Phase**: 20 câu hỏi benchmark, mỗi câu hỏi cần 2-3 lần gọi API (trích xuất entity + trả lời). Tổng cộng: 50 calls × 400 tokens ≈ 20,000 tokens.
- **Tổng Token Usage**: Khoảng 24,000 tokens (tương đương với chi phí khoảng 0.01-0.02 USD với OpenAI pricing hiện tại).

### Time Usage
- **Indexing Phase**: Xử lý 10 văn bản với delay 1 giây giữa các calls để tránh rate limit. Thời gian thực thi: khoảng 15-20 giây.
- **Graph Construction**: Xây dựng đồ thị NetworkX từ triples và tạo visualization: khoảng 5-10 giây.
- **Querying & Evaluation Phase**: Chạy 20 câu hỏi với 2 hệ thống (Flat RAG và Graph RAG), mỗi câu hỏi mất 5-10 giây. Tổng thời gian: khoảng 3-5 phút.
- **Tổng Time Usage**: Khoảng 5-7 phút cho toàn bộ pipeline (bao gồm thời gian chờ API responses).

### Lưu ý
- Chi phí token có thể thay đổi tùy thuộc vào độ dài văn bản và độ phức tạp của câu hỏi.
- Thời gian thực thi phụ thuộc vào tốc độ mạng và rate limit của OpenAI API.
- Để tối ưu chi phí, có thể sử dụng mô hình rẻ hơn hoặc batch processing trong production.
