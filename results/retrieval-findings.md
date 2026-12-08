# Financial RAG Retrieval PoC — Findings and Evaluation Report

## 1. Project Overview

### 1.1 Objective

The objective of this Proof of Concept (PoC) is to evaluate different information retrieval approaches for a financial Retrieval-Augmented Generation (RAG) system.

The experiment compares four retrieval methods:

1. BGE-M3 Dense Retrieval
2. BM25 Keyword Retrieval
3. Hybrid Retrieval using Reciprocal Rank Fusion (RRF)
4. Hybrid Retrieval with BGE Reranker v2-M3

The evaluation focuses on retrieval accuracy, ranking quality, execution time, and resource consumption.

### 1.2 Dataset

The benchmark uses six 2024 financial annual reports:

- NVIDIA
- Alphabet
- Amazon
- Apple
- Microsoft
- Walmart

The documents were processed and divided into searchable chunks.

| Dataset information | Value |
|---|---:|
| Annual reports | 6 |
| Total chunks | 3,960 |
| Text chunks | 3,577 |
| Table chunks | 383 |
| Average chunk size | Approximately 1,000 characters |
| Chunk overlap | 150 characters |
| Benchmark questions | 25 |
| Answerable questions | 25 |

The benchmark questions have manually verified expected answers and source chunk IDs. These expected chunk IDs are used to evaluate retrieval performance.

### 1.3 Embedding Configuration

BGE-M3 was used to generate document and query embeddings.

| Configuration | Value |
|---|---|
| Embedding model | BGE-M3 |
| Embedding dimension | 1,024 |
| Embedding file | `data/embeddings.npy` |
| Embedding shape | `(3960, 1024)` |
| Data type | float32 |

---

## 2. Retrieval Architecture

### 2.1 BGE-M3 Dense Retrieval

Dense retrieval converts documents and queries into numerical vectors called embeddings.

The system calculates cosine similarity between the query embedding and document embeddings. Documents with higher similarity scores are ranked higher.

Configuration:
- Embedding model: BGE-M3
- Similarity: Cosine similarity
- Retrieval depth: Top 5 for baseline evaluation

### 2.2 BM25 Keyword Retrieval

BM25 is a lexical retrieval algorithm that ranks documents based on keyword matching.

It considers factors such as:
- How frequently query terms appear in a document.
- How rare those terms are across the document collection.
- Document length.

The implementation uses the `rank-bm25` Python library.

BM25 is useful for matching exact financial terms, company names, accounting terminology, and numerical references.

### 2.3 Hybrid Retrieval — Reciprocal Rank Fusion

Hybrid retrieval combines Dense Retrieval and BM25.

For each question:
1. Dense Retrieval retrieves the top 20 candidates.
2. BM25 retrieves the top 20 candidates.
3. Reciprocal Rank Fusion combines both rankings.
4. RRF produces a final ranking of 20 candidates.

The RRF formula is:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:
- \(d\) is a document chunk.
- \(R\) represents the retrieval result lists.
- \(rank_r(d)\) is the rank of the chunk in a result list.
- \(k\) is the RRF constant.

The experiment uses:

\[
k=60
\]

A higher RRF score indicates a chunk that ranks well across the retrieval lists.

### 2.4 BGE Reranker v2-M3

The reranker is used after hybrid retrieval to improve the ordering of candidate chunks.

Instead of comparing independently generated embeddings, a cross-encoder evaluates each query and candidate document together.

Pipeline:
1. Receive the 20 candidates from Hybrid Retrieval.
2. Pair the question with each candidate.
3. Use BGE Reranker v2-M3 to calculate relevance scores.
4. Apply sigmoid normalization to the model logits.
5. Sort candidates by reranker score.
6. Return the top 5 candidates.

The reranker uses batches of 4 and a maximum sequence length of 512 tokens.

**Important:** Sigmoid-normalized reranker scores are ranking scores, not calibrated probabilities.

---

## 3. Evaluation Methodology

### 3.1 Evaluation Metrics

Two retrieval metrics were used.

**Recall@5**

Recall@5 measures whether the expected relevant chunk is found within the top five retrieved results.

\[
Recall@5 =
\frac{\text{Queries with relevant chunk in top 5}}
{\text{Total queries}}
\]

**Mean Reciprocal Rank (MRR)**

MRR measures how highly the first relevant result appears in the ranking.

\[
MRR = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

A higher MRR indicates that relevant results tend to appear closer to the top.

### 3.2 Evaluation Configuration

| Configuration | Value |
|---|---:|
| Total benchmark questions | 25 |
| Relevant expected chunk IDs | Manually verified |
| Evaluation cutoff | Top 5 |
| Dense candidates for hybrid | 20 |
| BM25 candidates for hybrid | 20 |
| RRF constant | 60 |
| RRF output candidates | 20 |
| Final reranked candidates | 5 |

The evaluation measures whether the manually labeled expected chunk IDs are retrieved. It does not directly measure whether an LLM generates a factually correct answer.

---

## 4. Retrieval Evaluation Results

### 4.1 Overall Comparison

The following results were obtained from `results/retrieval_comparison_results.json`.

| Retrieval method | Recall@5 | MRR |
|---|---:|---:|
| BGE-M3 Dense | 0.6400 | 0.4347 |
| BM25 | 0.0800 | 0.0300 |
| Hybrid RRF | 0.2600 | 0.1313 |
| Hybrid + BGE Reranker | **0.6600** | **0.4973** |

### 4.2 Results Visualization

**Recall@5**

| Method | Recall |
|---|---:|
| BGE-M3 Dense | 64% |
| BM25 | 8% |
| Hybrid RRF | 26% |
| Hybrid + BGE Reranker | 66% |

**MRR**

| Method | MRR |
|---|---:|
| BGE-M3 Dense | 0.4347 |
| BM25 | 0.0300 |
| Hybrid RRF | 0.1313 |
| Hybrid + BGE Reranker | 0.4973 |

### 4.3 Interpretation

**BGE-M3 Dense Retrieval**

Dense retrieval achieved a Recall@5 of 0.64 and an MRR of 0.4347.

This demonstrates that semantic similarity is useful for retrieving relevant information from financial reports, even when the query and source text do not use exactly the same words.

**BM25 Keyword Retrieval**

BM25 achieved a Recall@5 of 0.08 and an MRR of 0.03.

Its performance was substantially lower than dense retrieval on this benchmark. This suggests that exact keyword matching alone was insufficient for many of the financial questions.

However, this result does not mean BM25 is generally ineffective. Its performance depends on query wording, document content, tokenization, and corpus characteristics.

**Hybrid RRF**

Hybrid RRF achieved a Recall@5 of 0.26 and an MRR of 0.1313.

Although it combines dense and keyword retrieval, its top-five performance was lower than dense retrieval alone.

One possible explanation is that the fusion ranking changed the order of relevant candidates, moving some expected chunks below the top-five cutoff.

This demonstrates that combining retrieval methods does not automatically guarantee better results. The fusion strategy and candidate ranking must also be evaluated.

**Hybrid + BGE Reranker**

The reranked pipeline achieved the highest scores:

- Recall@5: 0.66
- MRR: 0.4973

Compared with Hybrid RRF, reranking improved Recall@5 by 0.40 and MRR by 0.3660.

Compared with Dense Retrieval, it improved:

- Recall@5 by 0.02 (2 percentage points).
- MRR by 0.0626.

This suggests that the reranker can improve the ordering of candidate chunks and slightly outperform the dense baseline on this benchmark.

However, the improvement over Dense Retrieval is modest. The results should not be interpreted as proof that the hybrid pipeline is always superior.

---

## 5. Resource and Performance Evaluation

Resource measurements were collected separately for the hybrid retrieval and reranking scripts.

### 5.1 Hybrid Retrieval Performance

The results were collected from `src/hybrid_retrieval.py`.

| Measurement | Result |
|---|---:|
| Total questions | 25 |
| Total chunks | 3,960 |
| Data loading time | 0.05 seconds |
| Index preparation time | 0.22 seconds |
| Question retrieval time | 71.92 seconds |
| Total execution time | 72.20 seconds |
| Average time per question | 2.88 seconds |
| RAM before execution | 42.13 MB |
| RAM after loading | 68.37 MB |
| RAM after index preparation | 118.63 MB |
| RAM after processing | 120.27 MB |
| Peak sampled RAM | 121.02 MB |

**Analysis**

Hybrid retrieval used approximately 121 MB of peak sampled process RAM.

Index preparation was relatively fast, taking only 0.22 seconds.

However, processing all 25 questions took 71.92 seconds. This stage includes query embedding and retrieval operations, not just RRF fusion.

The results indicate that hybrid retrieval had relatively low memory requirements but took longer to process the benchmark questions.

### 5.2 BGE Reranker Performance

The reranker was evaluated using `src/rerank_pipeline.py`.

| Measurement | Result |
|---|---:|
| Total questions | 25 |
| Candidates per question | 20 |
| Final results per question | 5 |
| Device | NVIDIA RTX 4050 Laptop GPU |
| Total reranking time | 14.05 seconds |
| Average time per question | 0.56 seconds |
| RAM before model loading | 564.06 MB |
| RAM after model loading | 988.80 MB |
| RAM after reranking | 1,324.51 MB |
| Peak sampled RAM | 3,150.09 MB |
| Peak GPU memory | 2,226.84 MB |

**Analysis**

The reranker processed 500 query-document candidate pairs across 25 questions.

It completed reranking in 14.05 seconds, averaging 0.56 seconds per question.

The model used approximately 2.23 GB of peak GPU memory.

The sampled peak process RAM was approximately 3.15 GB. RAM monitoring used periodic samples, so this value is an observed sampled peak rather than a guaranteed exact maximum.

The results demonstrate that BGE Reranker v2-M3 can run on the available RTX 4050 Laptop GPU with the selected batch configuration.

### 5.3 Resource Comparison

| Resource | Hybrid Retrieval | BGE Reranker |
|---|---:|---:|
| Execution time | 72.20 seconds | 14.05 seconds |
| Peak sampled RAM | 121.02 MB | 3,150.09 MB |
| Peak GPU memory | Not measured | 2,226.84 MB |
| Questions processed | 25 | 25 |

The two scripts were measured separately. Their execution times and memory measurements should not be treated as one end-to-end pipeline measurement.

Hybrid retrieval has lower observed RAM usage, while the reranker requires considerably more memory because it loads a neural model.

---

## 6. Limitations

Several limitations should be considered when interpreting these results.

### 6.1 Small Benchmark Dataset

The evaluation contains only 25 questions.

Although the questions cover the selected financial reports, a larger benchmark would provide stronger evidence of retrieval performance across different question types.

### 6.2 Ground Truth Chunk Dependency

The evaluation uses manually labeled expected chunk IDs.

A retrieved chunk may contain the correct answer but still be counted as incorrect if its ID differs from the expected chunk ID.

For example, during the Microsoft revenue question (Q009), the reranker retrieved another chunk containing the correct revenue figure, but the strict chunk-ID evaluator did not recognize it as the expected chunk.

This demonstrates a limitation of exact chunk-ID evaluation.

### 6.3 BM25 Performance

BM25 performed poorly on the current benchmark.

Further experimentation with tokenization, financial terminology, and query preprocessing may improve keyword retrieval performance.

### 6.4 RRF Ranking

RRF did not outperform dense retrieval in the current experiment.

The value of the RRF constant and the number of candidates retrieved from each method may affect the final ranking.

### 6.5 Resource Measurement

Hybrid retrieval and reranking were measured in separate script executions.

The measurements do not represent a single continuous end-to-end request.

In addition, GPU memory was measured for the reranking stage but not for hybrid retrieval.

### 6.6 Answer Generation Not Evaluated

This experiment focuses on retrieval rather than the complete RAG pipeline.

It does not evaluate:
- LLM answer correctness.
- Faithfulness to retrieved evidence.
- Citation accuracy.
- Hallucination rate.
- User response quality.

These areas require separate evaluation.

---

## 7. Recommendations and Future Improvements

Based on the current results, the following improvements are recommended:

1. **Expand the benchmark dataset:** Add more questions covering financial statements, revenue, expenses, cash flow, balance sheets, and tables.
2. **Improve ground truth evaluation:** Allow multiple valid evidence chunk IDs when different chunks contain the same correct answer.
3. **Tune hybrid retrieval:** Experiment with different candidate counts and RRF constants.
4. **Improve BM25 preprocessing:** Evaluate financial-specific tokenization and query preprocessing.
5. **Optimize retrieval latency:** Investigate query embedding time and dense similarity computation separately.
6. **Evaluate the complete RAG pipeline:** Measure answer correctness, faithfulness, and citation accuracy.
7. **Repeat performance tests:** Run multiple trials to understand performance variation and report average execution time.

---

## 8. Final Conclusion

This PoC evaluated four retrieval approaches for financial annual reports using a dataset of 3,960 chunks and 25 benchmark questions.

The results show that BGE-M3 Dense Retrieval provided a strong baseline, achieving a Recall@5 of 0.64 and an MRR of 0.4347.

BM25 performed poorly on this particular dataset, while Hybrid RRF did not outperform dense retrieval.

The combination of Hybrid Retrieval and BGE Reranker v2-M3 achieved the best overall result, with a Recall@5 of 0.66 and an MRR of 0.4973.

The reranker improved the hybrid ranking substantially and produced a modest improvement over dense retrieval alone.

From the resource evaluation, hybrid retrieval required relatively little process RAM, while the reranker used approximately 2.23 GB of GPU memory and completed the 25-question reranking benchmark in 14.05 seconds.

Overall, the experiment demonstrates that combining semantic retrieval, keyword retrieval, and neural reranking is a feasible approach for a financial RAG system. However, the current results also show that hybrid retrieval requires careful tuning and that a larger benchmark is necessary before making stronger conclusions.

**Final finding:** Hybrid Retrieval + BGE Reranker v2-M3 achieved the best measured retrieval performance in this PoC, but its improvement over BGE-M3 Dense Retrieval was modest. Further evaluation and optimization are recommended before selecting it as the final production retrieval architecture.
