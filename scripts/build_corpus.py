"""Builds data/corpus/papers.jsonl -- a curated mini-corpus of RAG / IR research papers.

Each record is a structured, *paraphrased* summary written for this project (not the original
text). Figures are rounded summaries of what the papers report; consult the originals for exact values.
Run:  python scripts/build_corpus.py
"""

import json
from pathlib import Path

P = []


def paper(id, title, authors, year, venue, **sections):
    P.append({"id": id, "title": title, "authors": authors, "year": year, "venue": venue, "sections": sections})


paper("lewis2020rag", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
      ["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "et al."], 2020, "NeurIPS",
      abstract="Large pretrained language models store factual knowledge in their parameters, but they cannot "
               "easily update that knowledge or show where an answer came from. This paper combines a parametric "
               "memory, a pretrained seq2seq generator, with a non-parametric memory, a dense vector index of "
               "Wikipedia accessed by a neural retriever. We propose RAG, a general fine-tuning recipe in which "
               "retriever and generator are trained end to end.",
      method="The retriever is Dense Passage Retrieval (DPR), a bi-encoder built on BERT, and the generator is BART-large. "
             "Two variants are introduced: RAG-Sequence uses the same retrieved passage for the whole output, while "
             "RAG-Token can attend to a different passage for every generated token. Retrieved documents are treated "
             "as a latent variable and marginalised with a top-k approximation. Only the query encoder and the "
             "generator are fine-tuned; the document encoder and the 21 million passage Wikipedia index stay frozen.",
      experiments="Open-domain question answering is evaluated on Natural Questions, TriviaQA, WebQuestions and "
                  "CuratedTREC with exact match (EM). Abstractive generation is evaluated on MS MARCO and Jeopardy "
                  "question generation with BLEU and ROUGE-L, and fact verification on FEVER with label accuracy.",
      results="RAG set a new state of the art on the four open-domain QA datasets, outperforming both extractive "
              "retrieve-and-read pipelines and closed-book T5. Human raters judged RAG generations more factual and "
              "more specific than a BART baseline. Swapping the index (for example a 2016 versus 2018 Wikipedia dump) "
              "updated the model's world knowledge without retraining.",
      limitations="The document encoder is frozen, so the index cannot adapt to the task. The model can still "
                  "hallucinate when retrieval fails, and retrieving from a 21M passage index adds memory and "
                  "latency overhead compared with closed-book generation.")

paper("karpukhin2020dpr", "Dense Passage Retrieval for Open-Domain Question Answering",
      ["Vladimir Karpukhin", "Barlas Oguz", "Sewon Min", "et al."], 2020, "EMNLP",
      abstract="Open-domain QA traditionally relies on sparse retrieval such as TF-IDF or BM25. This work shows that "
               "retrieval can be implemented using dense representations alone, learned from a small number of "
               "question-passage pairs with a simple dual-encoder framework.",
      method="Two independent BERT-base encoders map questions and passages to 768-dimensional vectors; relevance is "
             "the inner product. Training uses a contrastive loss with in-batch negatives plus one hard negative per "
             "question mined with BM25. Passages are pre-encoded and searched with FAISS maximum inner product search.",
      experiments="Retrieval is evaluated with top-20 and top-100 retrieval accuracy (whether any of the top-k passages "
                  "contains the answer) on Natural Questions, TriviaQA, WebQuestions, CuratedTREC and SQuAD. End-to-end "
                  "QA uses a BERT reader and exact match.",
      results="DPR outperforms a strong Lucene BM25 system by 9 to 19 points absolute in top-20 accuracy; on Natural "
              "Questions top-20 accuracy rises from about 59 percent with BM25 to about 78 percent with DPR. Combining "
              "BM25 and DPR scores linearly helps further on some datasets.",
      limitations="DPR underperforms BM25 on SQuAD, where questions have high lexical overlap with the passage, and on "
                  "queries with rare entities. It needs labelled question-passage pairs, and the passage index must be "
                  "re-encoded whenever the encoder changes.")

paper("khattab2020colbert", "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
      ["Omar Khattab", "Matei Zaharia"], 2020, "SIGIR",
      abstract="Cross-encoder rankers based on BERT are accurate but too slow to score large candidate sets. ColBERT "
               "introduces a late interaction architecture that encodes queries and documents independently into bags of "
               "contextualised token embeddings and compares them cheaply.",
      method="Every query token embedding is matched to its most similar document token embedding (MaxSim) and the "
             "maxima are summed to produce the relevance score. Document token embeddings are computed offline, so only "
             "the short query is encoded at search time. ColBERT can re-rank BM25 candidates or perform end-to-end "
             "retrieval with a FAISS index over token vectors.",
      experiments="Evaluation on MS MARCO passage ranking uses MRR@10, and TREC CAR is also reported. Efficiency is measured "
                  "as query latency and FLOPs per query.",
      results="ColBERT matches the effectiveness of BERT cross-encoder re-ranking (MRR@10 around 0.36 on MS MARCO) while "
              "being roughly two orders of magnitude faster and requiring far fewer FLOPs per query.",
      limitations="Storing one vector per token makes the index many times larger than a single-vector dense index, "
                  "which raises memory and storage costs for large corpora.")

paper("santhanam2022colbertv2", "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction",
      ["Keshav Santhanam", "Omar Khattab", "Jon Saad-Falcon", "Christopher Potts", "Matei Zaharia"], 2022, "NAACL",
      abstract="Late interaction models are strong but their token-level index has a large footprint. ColBERTv2 couples "
               "an aggressive residual compression mechanism with a denoised supervision strategy to improve both quality "
               "and space efficiency.",
      method="Token embeddings are represented as a centroid identifier plus a quantised residual, using one or two bits "
             "per dimension. Training distils from a cross-encoder teacher with hard negatives mined by an earlier "
             "ColBERT model. The PLAID engine later accelerates search over the compressed index.",
      experiments="In-domain evaluation uses MS MARCO; out-of-domain evaluation uses BEIR, Wikipedia open QA and the new "
                  "LoTTE benchmark of long-tail topics, reporting nDCG@10, MRR@10 and Success@5.",
      results="ColBERTv2 achieves state-of-the-art quality within and outside the training domain while reducing the "
              "index size by six to ten times relative to the original ColBERT.",
      limitations="Compression adds engineering complexity, and search latency still depends on decompression and on the "
                  "number of candidate centroids probed.")

paper("robertson2009bm25", "The Probabilistic Relevance Framework: BM25 and Beyond",
      ["Stephen Robertson", "Hugo Zaragoza"], 2009, "Foundations and Trends in Information Retrieval",
      abstract="This monograph presents the probabilistic relevance framework from which the BM25 ranking function is "
               "derived, and its extension BM25F for documents with multiple fields.",
      method="BM25 scores a document as a sum over query terms of an inverse document frequency weight multiplied by a "
             "saturated term frequency. The parameter k1 controls how quickly term frequency saturates and the parameter "
             "b controls document length normalisation. Typical values are k1 between 1.2 and 2.0 and b around 0.75.",
      experiments="The framework is discussed against decades of TREC ad hoc retrieval evaluations, using mean average "
                  "precision (MAP) and precision at rank cutoffs.",
      results="BM25 remains a robust, training-free baseline that is hard to beat across collections and is the default "
              "ranking function in Lucene, Elasticsearch and OpenSearch.",
      limitations="BM25 relies on exact lexical matching and therefore suffers from vocabulary mismatch: synonyms and "
                  "paraphrases of the query terms receive no credit, and term order and semantics are ignored.")

paper("thakur2021beir", "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models",
      ["Nandan Thakur", "Nils Reimers", "Andreas Rücklé", "Abhishek Srivastava", "Iryna Gurevych"], 2021,
      "NeurIPS Datasets and Benchmarks",
      abstract="Neural retrievers are usually evaluated in-domain. BEIR is a heterogeneous benchmark of 18 publicly "
               "available datasets across diverse tasks and domains for zero-shot evaluation of retrieval models.",
      method="BEIR unifies datasets such as MS MARCO, TREC-COVID, NFCorpus, Natural Questions, HotpotQA, FiQA, ArguAna, "
             "Touche, Quora, DBPedia, SciDocs, FEVER, Climate-FEVER and SciFact into one format. Ten retrieval systems "
             "spanning lexical, sparse, dense, late-interaction and re-ranking architectures are compared.",
      experiments="All models are trained on MS MARCO and evaluated zero-shot. The primary metric is nDCG@10, with "
                  "Recall@100 also reported.",
      results="BM25 is a remarkably robust baseline. Re-ranking models (BM25 followed by a cross-encoder) and late "
              "interaction models achieve the best zero-shot performance on average, while many dense retrievers trained "
              "on MS MARCO generalise poorly and underperform BM25 on numerous datasets.",
      limitations="Several datasets have incomplete relevance judgements, which penalises systems that retrieve relevant "
                  "but unjudged documents, and the benchmark is English only.")

paper("nogueira2019monobert", "Passage Re-ranking with BERT",
      ["Rodrigo Nogueira", "Kyunghyun Cho"], 2019, "arXiv",
      abstract="We describe a simple re-implementation of BERT for query-based passage re-ranking that became the first "
               "neural model to top the MS MARCO passage leaderboard.",
      method="The query and a candidate passage are concatenated and fed jointly to BERT as a cross-encoder; the [CLS] "
             "representation is passed to a classifier that predicts relevance. Candidates are first retrieved with BM25 "
             "(top 1000) and then re-ranked by the predicted probability.",
      experiments="Experiments use MS MARCO passage ranking with MRR@10 and the TREC Complex Answer Retrieval (TREC-CAR) "
                  "dataset with MAP.",
      results="The model improved the previous state of the art on MS MARCO by about 27 percent relative in MRR@10.",
      limitations="A cross-encoder must run a full BERT forward pass for every query-passage pair, so re-ranking cost grows "
                  "linearly with the number of candidates and it cannot be used for first-stage retrieval.")

paper("cormack2009rrf", "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods",
      ["Gordon V. Cormack", "Charles L. A. Clarke", "Stefan Buettcher"], 2009, "SIGIR",
      abstract="Reciprocal Rank Fusion (RRF) is a simple method for combining the document rankings from multiple "
               "information retrieval systems without any training.",
      method="Each document receives a score equal to the sum over input rankings of 1 / (k + rank), where rank is its "
             "position in that ranking and k is a constant set to 60. Because only ranks are used, the raw scores of the "
             "systems never need to be normalised or calibrated against each other.",
      experiments="RRF is compared with Condorcet fusion, CombMNZ and supervised learning-to-rank methods on TREC ad hoc "
                  "and web track runs and the LETOR benchmark, measured with MAP.",
      results="RRF consistently yielded better results than any individual system and outperformed Condorcet fuse and "
              "standard learning-to-rank methods, despite having a single fixed parameter.",
      limitations="RRF ignores score magnitudes, so a system that is highly confident about one document receives no "
                  "extra weight; its benefit also depends on the input systems being individually reasonable.")

paper("gao2023hyde", "Precise Zero-Shot Dense Retrieval without Relevance Labels",
      ["Luyu Gao", "Xueguang Ma", "Jimmy Lin", "Jamie Callan"], 2023, "ACL",
      abstract="Zero-shot dense retrieval is hard without relevance labels. We propose HyDE, Hypothetical Document "
               "Embeddings, which pivots through a generated document instead of embedding the query directly.",
      method="An instruction-following language model (InstructGPT) is asked to write a hypothetical passage that answers "
             "the query. The passage may contain false details, but it captures relevance patterns. An unsupervised "
             "contrastive encoder (Contriever) embeds the hypothetical document, and that vector is used to search the "
             "real corpus, so the encoder's dense bottleneck filters out hallucinated specifics.",
      experiments="Evaluation covers web search on TREC DL19 and DL20 and low-resource BEIR tasks such as SciFact, "
                  "ArguAna, TREC-COVID, FiQA, DBPedia and TREC-NEWS, plus multilingual retrieval on Mr. TyDi, with nDCG@10 "
                  "and Recall@1000.",
      results="HyDE significantly outperforms the unsupervised Contriever and performs comparably to fine-tuned "
              "retrievers across tasks and languages, without any relevance labels.",
      limitations="Generating a hypothetical document adds a large language model call and its latency to every query, "
                  "and the approach depends on the generator having some knowledge of the topic.")

paper("izacard2022contriever", "Unsupervised Dense Information Retrieval with Contrastive Learning",
      ["Gautier Izacard", "Mathilde Caron", "Lucas Hosseini", "et al."], 2022, "TMLR",
      abstract="Dense retrievers need large labelled datasets and transfer poorly. We explore contrastive learning as a "
               "way to train unsupervised dense retrievers, called Contriever.",
      method="Positive pairs are built by independent random cropping of spans from the same document; negatives come "
             "from a MoCo-style queue of previous batches, which allows a very large number of negatives. The model is "
             "pre-trained on Wikipedia and CCNet and can optionally be fine-tuned on MS MARCO.",
      experiments="Zero-shot retrieval is evaluated on BEIR with nDCG@10 and Recall@100, and multilingual and cross-lingual "
                  "retrieval on Mr. TyDi and MKQA.",
      results="Without supervision, Contriever outperforms BM25 in Recall@100 on 11 of 15 BEIR datasets. After fine-tuning "
              "on MS MARCO it achieves strong results and enables cross-lingual retrieval across scripts.",
      limitations="Unsupervised Contriever still trails BM25 in nDCG@10 on several datasets, so top-ranked precision lags "
                  "even when recall is high.")

paper("asai2024selfrag", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
      ["Akari Asai", "Zeqiu Wu", "Yizhong Wang", "Avirup Sil", "Hannaneh Hajishirzi"], 2024, "ICLR",
      abstract="Indiscriminately retrieving a fixed number of passages can hurt a language model's versatility and lead "
               "to unhelpful responses. Self-RAG trains a single model that adaptively retrieves on demand and reflects on "
               "its own generations using special reflection tokens.",
      method="The model learns to emit reflection tokens: a Retrieve token decides whether retrieval is needed, ISREL "
             "judges whether a passage is relevant, ISSUP judges whether the output is supported by the passage, and "
             "ISUSE rates overall usefulness. A critic model labels training data offline, and the generator (Llama 2 at "
             "7B and 13B) is trained to predict both text and reflection tokens. At inference a segment-level beam search "
             "uses reflection token probabilities, with thresholds that control how often retrieval is triggered.",
      experiments="Tasks include PopQA and TriviaQA for open-domain QA, PubHealth and ARC-Challenge for closed-set "
                  "reasoning, Biography generation scored with FactScore, and ASQA long-form QA with citation precision "
                  "and citation recall.",
      results="Self-RAG outperforms ChatGPT and retrieval-augmented Llama 2-chat on most tasks, and shows large gains in "
              "factuality and in citation accuracy for long-form generation.",
      limitations="Training requires a critic and a large corpus of reflection-annotated data, and the model can still "
                  "produce outputs that are not fully supported by the cited evidence.")

paper("jeong2024adaptiverag", "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity",
      ["Soyeong Jeong", "Jinheon Baek", "Sukmin Cho", "Sung Ju Hwang", "Jong C. Park"], 2024, "NAACL",
      abstract="Simple questions do not need retrieval while complex multi-hop questions need iterative retrieval. "
               "Adaptive-RAG dynamically selects the most suitable strategy for each query based on its complexity.",
      method="A small classifier (T5-large) predicts query complexity as one of three levels: answerable without retrieval, "
             "answerable with single-step retrieval, or requiring multi-step iterative retrieval. Training labels are "
             "collected automatically from which strategy actually answers each question correctly, plus dataset biases. "
             "The predicted level routes the query to the corresponding pipeline.",
      experiments="Single-hop datasets are SQuAD, Natural Questions and TriviaQA; multi-hop datasets are MuSiQue, HotpotQA "
                  "and 2WikiMultiHopQA. Metrics are F1, exact match, accuracy and time per query.",
      results="Adaptive-RAG improves the balance between effectiveness and efficiency over always-retrieve and "
              "always-multi-step baselines, approaching the accuracy of multi-step methods at substantially lower cost.",
      limitations="The complexity classifier is small and its automatically derived labels are noisy, so misclassified "
                  "queries are routed to an unsuitable strategy.")

paper("yan2024crag", "Corrective Retrieval Augmented Generation",
      ["Shi-Qi Yan", "Jia-Chen Gu", "Yun Zhu", "Zhen-Hua Ling"], 2024, "arXiv",
      abstract="RAG depends heavily on the relevance of retrieved documents. Corrective RAG (CRAG) improves robustness "
               "when retrieval goes wrong.",
      method="A lightweight retrieval evaluator (a fine-tuned T5-large) scores retrieved documents and triggers one of "
             "three actions: Correct, Incorrect or Ambiguous. For Correct, a decompose-then-recompose algorithm keeps key "
             "strips of the documents and filters irrelevant text. For Incorrect, the documents are discarded and "
             "large-scale web search is used instead. Ambiguous combines both. CRAG is plug-and-play with RAG or Self-RAG.",
      experiments="Experiments cover PopQA (accuracy), Biography (FactScore), PubHealth and ARC-Challenge (accuracy).",
      results="CRAG significantly improves both standard RAG and Self-RAG across short- and long-form generation tasks.",
      limitations="Quality depends on the external retrieval evaluator, which must be fine-tuned, and web search adds "
                  "latency and exposes the system to unreliable sources.")

paper("jiang2023flare", "Active Retrieval Augmented Generation",
      ["Zhengbao Jiang", "Frank F. Xu", "Luyu Gao", "et al."], 2023, "EMNLP",
      abstract="Most retrieval-augmented models retrieve once based on the input. We propose FLARE, Forward-Looking "
               "Active REtrieval augmented generation, which decides when and what to retrieve during long-form generation.",
      method="FLARE iteratively generates a temporary next sentence. If any token in it has probability below a threshold, "
             "the sentence is used as a query (with low-confidence tokens masked or turned into questions) to retrieve "
             "documents, and the sentence is regenerated; otherwise it is accepted without retrieval.",
      experiments="Four knowledge-intensive long-form tasks are used: multihop QA on 2WikiMultihopQA, commonsense reasoning "
                  "on StrategyQA, long-form QA on ASQA and open-domain summarisation on WikiAsp, with EM, F1 and ROUGE.",
      results="FLARE achieves superior or competitive performance compared with single-time and fixed-interval retrieval "
              "baselines on all tasks.",
      limitations="Token probabilities are only an imperfect proxy for factual uncertainty, and repeated retrieval during "
                  "decoding increases latency.")

paper("mallen2023popqa", "When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories",
      ["Alex Mallen", "Akari Asai", "Victor Zhong", "Rajarshi Das", "Daniel Khashabi", "Hannaneh Hajishirzi"], 2023, "ACL",
      abstract="We study when language models memorise factual knowledge and when retrieval helps, using a new dataset "
               "called PopQA of entity-centric questions with popularity information.",
      method="PopQA contains 14k questions built from Wikidata triples, annotated with the monthly Wikipedia page views of "
             "the subject entity. The authors analyse accuracy as a function of popularity and model scale, and propose "
             "adaptive retrieval: retrieve only for questions whose entity popularity falls below a threshold tuned on a "
             "development set.",
      experiments="Ten models from GPT-Neo to GPT-3 are evaluated on PopQA and EntityQuestions with accuracy, with and "
                  "without BM25 or Contriever retrieval.",
      results="Language models struggle with less popular facts and scaling does not fix the long tail. Retrieval helps "
              "greatly for long-tail entities but can hurt for popular ones, and adaptive retrieval improves accuracy "
              "while reducing inference cost.",
      limitations="Popularity is an entity-level signal that is unavailable for many real queries, and the threshold must "
                  "be tuned per model.")

paper("liu2024lostmiddle", "Lost in the Middle: How Language Models Use Long Contexts",
      ["Nelson F. Liu", "Kevin Lin", "John Hewitt", "et al."], 2024, "TACL",
      abstract="We analyse how language models use long input contexts on tasks that require identifying relevant "
               "information within them.",
      method="Two controlled tasks are used: multi-document question answering, where one gold document is placed at "
             "varying positions among distractors from NaturalQuestions-Open, and synthetic key-value retrieval over JSON "
             "objects. Models include GPT-3.5-Turbo, Claude 1.3, MPT-30B-Instruct and LongChat-13B.",
      experiments="Accuracy is measured while varying the position of the relevant information and the total number of "
                  "documents in the context (10, 20, 30).",
      results="Performance follows a U-shaped curve: models are best when relevant information is at the beginning or end "
              "of the context and degrade significantly when it is in the middle, even for models built for long contexts.",
      limitations="The study uses a limited set of tasks and models from 2023; newer models trained for long context may "
                  "behave differently. For RAG it implies that reranking and placing the best passages first matters.")

paper("es2024ragas", "RAGAS: Automated Evaluation of Retrieval Augmented Generation",
      ["Shahul Es", "Jithin James", "Luis Espinosa-Anke", "Steven Schockaert"], 2024, "EACL (demo)",
      abstract="Evaluating RAG systems is challenging because multiple dimensions matter. RAGAS is a framework for "
               "reference-free evaluation of RAG pipelines.",
      method="Three quality aspects are scored with an LLM: faithfulness, the fraction of claims in the answer that can be "
             "inferred from the retrieved context; answer relevance, estimated by generating questions from the answer and "
             "measuring their similarity to the original question; and context relevance, the fraction of context "
             "sentences needed to answer the question.",
      experiments="The authors build WikiEval, with human judgements on these three aspects, and compare RAGAS against GPT "
                  "scoring and GPT ranking baselines by agreement with annotators.",
      results="RAGAS agrees with human judgements more closely than the baselines, particularly for faithfulness and "
              "answer relevance.",
      limitations="Scores depend on the judging LLM and its prompts, and context relevance proved the hardest aspect to "
                  "estimate reliably.")

paper("saadfalcon2024ares", "ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems",
      ["Jon Saad-Falcon", "Omar Khattab", "Christopher Potts", "Matei Zaharia"], 2024, "NAACL",
      abstract="ARES evaluates RAG systems on context relevance, answer faithfulness and answer relevance with "
               "lightweight trained judges instead of heavy human annotation.",
      method="Synthetic training data is generated by an LLM, and small LM judges are fine-tuned for each dimension. "
             "Prediction-powered inference (PPI) uses a small set of human-annotated points to correct judge errors and "
             "produce statistical confidence intervals for the scores.",
      experiments="Evaluation spans eight knowledge-intensive tasks from KILT, SuperGLUE and AIS, measuring how well ARES "
                  "ranks RAG configurations relative to human judgements (Kendall's tau).",
      results="ARES evaluates RAG systems accurately using only a few hundred human annotations and remains effective "
              "under domain shift.",
      limitations="Judges must be fine-tuned per domain, and PPI still needs a labelled validation set.")

paper("muennighoff2023mteb", "MTEB: Massive Text Embedding Benchmark",
      ["Niklas Muennighoff", "Nouamane Tazi", "Loïc Magne", "Nils Reimers"], 2023, "EACL",
      abstract="Text embeddings are usually evaluated on a narrow set of tasks. MTEB spans eight embedding tasks covering "
               "58 datasets and 112 languages.",
      method="Task categories are bitext mining, classification, clustering, pair classification, reranking, retrieval "
             "(which includes BEIR), semantic textual similarity and summarisation. More than 30 models are benchmarked "
             "with an open-source toolkit and a public leaderboard.",
      experiments="Retrieval tasks use nDCG@10, STS uses Spearman correlation, and classification uses accuracy.",
      results="No single text embedding method dominates across all tasks, which suggests the field has not converged on a "
              "universal embedding model; model choice should be driven by the target task.",
      limitations="Leaderboard results can be inflated by training on benchmark data, and aggregate scores hide large "
                  "per-domain differences.")

paper("wang2022e5", "Text Embeddings by Weakly-Supervised Contrastive Pre-training",
      ["Liang Wang", "Nan Yang", "Xiaolong Huang", "et al."], 2022, "arXiv",
      abstract="We present E5, a family of text embeddings trained with weak supervision signals from a curated "
               "large-scale text pair dataset called CCPairs.",
      method="CCPairs is mined from Reddit, Stack Exchange, Wikipedia, scientific papers and Common Crawl, then filtered "
             "with a consistency-based method. Models are pre-trained contrastively with in-batch negatives and optionally "
             "fine-tuned on labelled data. Inputs are prefixed with query: and passage: to distinguish asymmetric roles.",
      experiments="Evaluation uses BEIR for zero-shot retrieval and MTEB across 56 datasets.",
      results="E5 is the first model reported to outperform BM25 on BEIR in a zero-shot setting without any labelled data, "
              "and after fine-tuning it achieves the best MTEB results among models of comparable size at the time.",
      limitations="Forgetting the query and passage prefixes noticeably degrades quality, and the model has a limited "
                  "input length of 512 tokens.")

paper("chen2024bgem3", "BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings",
      ["Jianlv Chen", "Shitao Xiao", "Peitian Zhang", "et al."], 2024, "ACL Findings",
      abstract="M3-Embedding supports more than 100 languages, three retrieval functionalities and inputs from short "
               "sentences to long documents of up to 8192 tokens.",
      method="One model produces dense embeddings, lexical sparse weights and ColBERT-style multi-vector representations. "
             "A self-knowledge distillation approach uses the combination of the three relevance scores as a teacher "
             "signal. Efficient batching enables long-document training.",
      experiments="Benchmarks include MIRACL for multilingual retrieval, MKQA for cross-lingual retrieval and MLDR for long "
                  "document retrieval, with nDCG@10 and Recall@100.",
      results="M3-Embedding sets new state-of-the-art results on multilingual, cross-lingual and long-document retrieval, "
              "and the hybrid of dense plus sparse scores outperforms either alone.",
      limitations="The multi-vector mode carries the storage costs of late interaction, and the model is larger and "
                  "slower than small English-only embedders.")

paper("sarthi2024raptor", "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval",
      ["Parth Sarthi", "Salman Abdullah", "Aditi Tuli", "Shubh Khanna", "Anna Goldie", "Christopher D. Manning"], 2024, "ICLR",
      abstract="Retrieving only short contiguous chunks limits holistic understanding of long documents. RAPTOR builds a "
               "tree of recursive summaries and retrieves across levels of abstraction.",
      method="Text chunks are embedded and clustered with Gaussian mixture models after UMAP dimensionality reduction; each "
             "cluster is summarised by an LLM, and the summaries are clustered and summarised again until a root is reached. "
             "At query time a collapsed-tree strategy searches all nodes from every level at once.",
      experiments="Evaluation uses NarrativeQA (ROUGE, BLEU, METEOR), QASPER (F1) and QuALITY (accuracy) with readers such "
                  "as GPT-3, GPT-4 and UnifiedQA.",
      results="RAPTOR outperforms traditional chunk retrieval; coupled with GPT-4 it improves the best reported QuALITY "
              "accuracy by about 20 percent absolute.",
      limitations="Building the tree requires many LLM summarisation calls, and summaries can introduce or drop details.")

paper("edge2024graphrag", "From Local to Global: A Graph RAG Approach to Query-Focused Summarization",
      ["Darren Edge", "Ha Trinh", "Newman Cheng", "et al."], 2024, "arXiv",
      abstract="Vector RAG fails on global questions about an entire corpus, such as what the main themes are. GraphRAG "
               "builds an entity knowledge graph and community summaries to answer such sensemaking questions.",
      method="An LLM extracts entities, relationships and claims from source chunks to build a knowledge graph. The Leiden "
             "algorithm partitions the graph into hierarchical communities, and the LLM pre-generates a summary for each "
             "community. Global queries are answered map-reduce style: partial answers from community summaries are "
             "generated and then combined.",
      experiments="Two corpora of about one million tokens (podcast transcripts and news articles) are used, with an "
                  "LLM-as-judge comparing answers on comprehensiveness, diversity, empowerment and directness.",
      results="GraphRAG substantially improves comprehensiveness and diversity win rates over naive vector RAG for global "
              "sensemaking questions, while community summaries use far fewer tokens than summarising source text.",
      limitations="Graph construction requires many LLM calls, making indexing expensive, and the evaluation relies on "
                  "LLM judges rather than ground-truth answers.")

paper("formal2021splade", "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking",
      ["Thibault Formal", "Benjamin Piwowarski", "Stéphane Clinchant"], 2021, "SIGIR",
      abstract="SPLADE learns sparse representations that keep the efficiency of inverted indexes while adding semantic "
               "term expansion.",
      method="The BERT masked language modelling head projects each token onto the vocabulary; weights are passed through a "
             "log-saturation function and pooled into a sparse vector. A FLOPS regulariser encourages sparsity so the "
             "vectors can be served from an inverted index. Expansion terms let documents match synonyms not present in "
             "the text.",
      experiments="Evaluation on MS MARCO passage ranking (MRR@10, Recall@1000) and TREC DL 2019 (nDCG@10), with BEIR used "
                  "in follow-up versions.",
      results="SPLADE is competitive with dense retrievers on MS MARCO while remaining efficient on inverted indexes, and "
              "later versions generalise well zero-shot on BEIR.",
      limitations="Expansion increases posting list lengths and query latency, and the sparsity-effectiveness trade-off "
                  "needs careful regularisation tuning.")

paper("sun2023rankgpt", "Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents",
      ["Weiwei Sun", "Lingyong Yan", "Xinyu Ma", "et al."], 2023, "EMNLP",
      abstract="We investigate generative LLMs such as ChatGPT and GPT-4 for passage re-ranking in information retrieval.",
      method="Instead of scoring passages one by one, the LLM receives a set of numbered passages and outputs a permutation "
             "ranking them (listwise permutation generation). A sliding window strategy handles more candidates than fit "
             "in the context. The ranking ability is then distilled into small specialised models.",
      experiments="Evaluation uses TREC DL19 and DL20, BEIR and Mr. TyDi with nDCG, plus a new test set, NovelEval, built to "
                  "avoid contamination.",
      results="Properly instructed GPT-4 matches or surpasses state-of-the-art supervised rerankers, and a distilled "
              "440M-parameter model outperforms a 3B supervised model on BEIR.",
      limitations="LLM re-ranking is expensive and slow, results vary with prompt and window settings, and proprietary "
                  "models raise reproducibility concerns.")

paper("chen2024densex", "Dense X Retrieval: What Retrieval Granularity Should We Use?",
      ["Tong Chen", "Hongwei Wang", "Sihao Chen", "et al."], 2024, "EMNLP",
      abstract="The choice of retrieval unit, such as document, passage or sentence, is often overlooked. We propose "
               "propositions as a novel retrieval unit for dense retrieval.",
      method="A proposition is an atomic, self-contained expression that encapsulates a single fact in concise natural "
             "language. A fine-tuned Propositionizer model splits Wikipedia into propositions, producing the FactoidWiki "
             "corpus. Retrieval at passage, sentence and proposition granularity is compared with several dense retrievers.",
      experiments="Five open-domain QA datasets (Natural Questions, TriviaQA, WebQuestions, SQuAD, EntityQuestions) are "
                  "used, measuring passage Recall@5 and Recall@20 and downstream exact match under a fixed token budget.",
      results="Proposition-level retrieval outperforms sentence and passage retrieval, especially for unsupervised "
              "retrievers and for questions about long-tail entities, and it improves downstream QA when the reader has "
              "a limited token budget.",
      limitations="Propositionising a corpus requires running an LLM-based model over all text, increasing index size and "
                  "preprocessing cost.")

paper("xu2024retrievallong", "Retrieval meets Long Context Large Language Models",
      ["Peng Xu", "Wei Ping", "Xianchao Wu", "et al."], 2024, "ICLR",
      abstract="Is retrieval augmentation still useful when LLMs have long context windows? We compare retrieval and long "
               "context extension and their combination.",
      method="Llama 2-70B and GPT-43B are studied with context windows of 4K, 16K and 32K tokens, with and without "
             "retrieval of top-k chunks using retrievers such as Dragon, Contriever and OpenAI embeddings.",
      experiments="Nine long-context tasks are used, including QMSum, Qasper, NarrativeQA, QuALITY, MuSiQue, HotpotQA and "
                  "MultiFieldQA, with ROUGE, F1 and exact match.",
      results="A 4K context model with simple retrieval reaches performance comparable to a 16K model extended by "
              "fine-tuning, with much less computation. Retrieval improves long-context models too: Llama 2-70B with a "
              "32K window plus retrieval outperforms GPT-3.5-turbo-16k.",
      limitations="Results come from specific model families and tasks, and too many retrieved chunks can hurt because of "
                  "the lost-in-the-middle effect.")

paper("izacard2023atlas", "Atlas: Few-shot Learning with Retrieval Augmented Language Models",
      ["Gautier Izacard", "Patrick Lewis", "Maria Lomeli", "et al."], 2023, "JMLR",
      abstract="Atlas is a retrieval-augmented language model designed to learn knowledge-intensive tasks from very few "
               "training examples.",
      method="A Contriever-based retriever is trained jointly with a T5 Fusion-in-Decoder reader. Several retriever training "
             "objectives are compared, including attention distillation and perplexity distillation, together with "
             "strategies for keeping the document index up to date during training.",
      experiments="Evaluation covers MMLU, KILT, Natural Questions, TriviaQA, FEVER and temporal QA, using accuracy and "
                  "exact match in few-shot and full data settings.",
      results="With only 64 training examples Atlas reaches over 42 percent accuracy on Natural Questions, outperforming a "
              "540B-parameter PaLM model by about 3 points despite having 50 times fewer parameters.",
      limitations="Re-indexing the corpus as the retriever changes is expensive, and the system is more complex to train "
                  "than a closed-book model.")

paper("guu2020realm", "REALM: Retrieval-Augmented Language Model Pre-Training",
      ["Kelvin Guu", "Kenton Lee", "Zora Tung", "Panupong Pasupat", "Ming-Wei Chang"], 2020, "ICML",
      abstract="REALM augments language model pre-training with a latent knowledge retriever that lets the model retrieve "
               "and attend over documents from Wikipedia.",
      method="The retriever is trained unsupervised through the masked language modelling objective, backpropagating "
             "through a retrieval step over millions of documents. Maximum inner product search (MIPS) makes retrieval "
             "tractable, and the document index is refreshed asynchronously during pre-training.",
      experiments="Open-domain QA is evaluated on Natural Questions, WebQuestions and CuratedTREC with exact match.",
      results="REALM outperforms previous state-of-the-art methods by 4 to 16 points absolute accuracy, while also providing "
              "interpretability through the retrieved documents.",
      limitations="Asynchronous index refreshes make pre-training computationally demanding, and the approach was "
                  "demonstrated mainly on extractive QA.")

paper("trivedi2023ircot", "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions",
      ["Harsh Trivedi", "Niranjan Balasubramanian", "Tushar Khot", "Ashish Sabharwal"], 2023, "ACL",
      abstract="One-step retrieve-and-read is insufficient for multi-step questions because what to retrieve depends on what "
               "has already been derived. IRCoT interleaves retrieval with chain-of-thought reasoning.",
      method="After each generated chain-of-thought sentence, the sentence is used as a new query to retrieve more "
             "paragraphs, and the expanded context is used to generate the next reasoning step. A reader then produces "
             "the final answer from all collected paragraphs. The method needs no training.",
      experiments="Four multi-step QA datasets are used: HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC, with Flan-T5 and GPT-3 "
                  "models, measuring retrieval recall and answer F1.",
      results="IRCoT improves retrieval by up to 21 points and downstream QA by up to 15 points over one-step retrieval, and "
              "also reduces factual errors in the generated reasoning.",
      limitations="Each reasoning step triggers a retrieval call, which multiplies latency and cost, and the method relies "
                  "on the base model producing useful intermediate reasoning.")

out = Path(__file__).resolve().parents[1] / "data" / "corpus" / "papers.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as fh:
    for p in P:
        fh.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"wrote {len(P)} papers -> {out}")
