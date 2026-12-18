"""Builds the evaluation sets.

data/eval/qa.jsonl      retrieval QA: query, relevant paper ids, answer key phrase, query type
data/eval/router.jsonl  adaptive-retrieval labels: retrieve | parametric | abstain

Query types: ``lexical`` reuses the paper's wording; ``paraphrase`` deliberately avoids it
(vocabulary mismatch), which is where semantic and hybrid retrieval should help.
"""

import json
from pathlib import Path

QA = [
    # (query, [relevant ids], answer phrase, type)
    ("Which retriever and generator does the original RAG model combine?", ["lewis2020rag"], "bart", "lexical"),
    ("What is the difference between RAG-Sequence and RAG-Token?", ["lewis2020rag"], "rag-token", "lexical"),
    ("How can a retrieval-augmented model update its world knowledge without retraining?", ["lewis2020rag"], "index", "paraphrase"),
    ("Which parts of the RAG model stay frozen during fine-tuning?", ["lewis2020rag"], "frozen", "lexical"),
    ("How much better is DPR than BM25 in top-20 retrieval accuracy on Natural Questions?", ["karpukhin2020dpr"], "78", "lexical"),
    ("How are hard negatives obtained when training the dual encoder for passage retrieval?", ["karpukhin2020dpr"], "bm25", "lexical"),
    ("On which dataset does dense passage retrieval lose to sparse lexical search because of word overlap?", ["karpukhin2020dpr"], "squad", "paraphrase"),
    ("What scoring operator does late interaction use to compare query and document tokens?", ["khattab2020colbert"], "maxsim", "lexical"),
    ("Why is the token-level index of late interaction models so large?", ["khattab2020colbert", "santhanam2022colbertv2"], "vector", "paraphrase"),
    ("How does ColBERTv2 shrink the size of its index?", ["santhanam2022colbertv2"], "residual", "lexical"),
    ("Which benchmark of long-tail topics was introduced alongside ColBERTv2?", ["santhanam2022colbertv2"], "lotte", "lexical"),
    ("What do the k1 and b parameters control in BM25?", ["robertson2009bm25"], "saturat", "lexical"),
    ("Why does keyword ranking fail when the user's words differ from the document's words?", ["robertson2009bm25"], "vocabulary mismatch", "paraphrase"),
    ("How many datasets does BEIR contain and what is its main metric?", ["thakur2021beir"], "ndcg@10", "lexical"),
    ("Do dense retrievers trained on MS MARCO generalise well to new domains?", ["thakur2021beir"], "generalise poorly", "lexical"),
    ("Which family of systems performed best on average in zero-shot heterogeneous retrieval evaluation?", ["thakur2021beir"], "re-ranking", "paraphrase"),
    ("How does a BERT cross-encoder score a query and a passage?", ["nogueira2019monobert"], "concatenated", "lexical"),
    ("Why can't a cross-encoder be used for first-stage retrieval?", ["nogueira2019monobert"], "forward pass", "paraphrase"),
    ("What is the formula of reciprocal rank fusion and what value of k is used?", ["cormack2009rrf"], "60", "lexical"),
    ("How can rankings from several search systems be merged without normalising their scores?", ["cormack2009rrf"], "rank", "paraphrase"),
    ("What does HyDE embed instead of the original query?", ["gao2023hyde"], "hypothetical", "lexical"),
    ("Which approach writes a fake answer passage with an instruction-tuned model and searches with its embedding?", ["gao2023hyde"], "hypothetical", "paraphrase"),
    ("How are positive pairs created for unsupervised contrastive training of Contriever?", ["izacard2022contriever"], "cropping", "lexical"),
    ("On how many BEIR datasets does unsupervised Contriever beat BM25 in Recall@100?", ["izacard2022contriever"], "11", "lexical"),
    ("What are the reflection tokens used by Self-RAG?", ["asai2024selfrag"], "isrel", "lexical"),
    ("Which model learns to decide on its own whether to fetch passages and then critiques its output?", ["asai2024selfrag"], "retrieve token", "paraphrase"),
    ("How is citation quality measured for long-form answers in Self-RAG?", ["asai2024selfrag"], "citation precision", "lexical"),
    ("How does Adaptive-RAG decide which retrieval strategy to use?", ["jeong2024adaptiverag"], "classifier", "lexical"),
    ("Which method routes simple questions to no retrieval and hard multi-hop questions to iterative retrieval?", ["jeong2024adaptiverag"], "multi-step", "paraphrase"),
    ("What are the three actions triggered by the retrieval evaluator in Corrective RAG?", ["yan2024crag"], "ambiguous", "lexical"),
    ("What does CRAG do when the retrieved documents are judged incorrect?", ["yan2024crag"], "web search", "lexical"),
    ("Which system falls back to searching the internet when its retrieved evidence looks wrong?", ["yan2024crag"], "web search", "paraphrase"),
    ("When does FLARE trigger retrieval during generation?", ["jiang2023flare"], "probability", "lexical"),
    ("Which approach looks ahead at the next sentence and retrieves only if the model is unsure about some words?", ["jiang2023flare"], "threshold", "paraphrase"),
    ("What is the PopQA dataset and what extra information does it contain?", ["mallen2023popqa"], "popularity", "lexical"),
    ("Can retrieval hurt accuracy for questions about well-known entities?", ["mallen2023popqa"], "popular", "paraphrase"),
    ("Does scaling language models fix knowledge about rare facts?", ["mallen2023popqa"], "long tail", "paraphrase"),
    ("What is the lost in the middle effect?", ["liu2024lostmiddle"], "u-shaped", "lexical"),
    ("Where in a long prompt should the most relevant passage be placed for best accuracy?", ["liu2024lostmiddle"], "beginning", "paraphrase"),
    ("Which metrics does RAGAS define for reference-free evaluation?", ["es2024ragas"], "faithfulness", "lexical"),
    ("How does RAGAS estimate answer relevance?", ["es2024ragas"], "generating questions", "lexical"),
    ("What is prediction-powered inference used for in ARES?", ["saadfalcon2024ares"], "confidence intervals", "lexical"),
    ("Which evaluation framework trains small judge models on synthetic data and corrects them with a few human labels?", ["saadfalcon2024ares"], "ppi", "paraphrase"),
    ("How many tasks, datasets and languages does MTEB cover?", ["muennighoff2023mteb"], "112", "lexical"),
    ("Is there a single best text embedding model across all tasks?", ["muennighoff2023mteb"], "no single", "paraphrase"),
    ("What prefixes must be added to inputs for E5 embeddings?", ["wang2022e5"], "passage:", "lexical"),
    ("Which embedding model first beat BM25 zero-shot on BEIR without labelled data?", ["wang2022e5"], "first model", "lexical"),
    ("What three retrieval functionalities does BGE M3 support?", ["chen2024bgem3"], "multi-vector", "lexical"),
    ("What is the maximum input length of M3-Embedding?", ["chen2024bgem3"], "8192", "lexical"),
    ("Which embedding model is trained with self-knowledge distillation across dense, sparse and multi-vector scores?", ["chen2024bgem3"], "self-knowledge distillation", "lexical"),
    ("How does RAPTOR build its tree of summaries?", ["sarthi2024raptor"], "gaussian mixture", "lexical"),
    ("Which method clusters chunks and recursively summarises them so it can answer questions needing a whole-book view?", ["sarthi2024raptor"], "recursive", "paraphrase"),
    ("How does GraphRAG answer global sensemaking questions over a corpus?", ["edge2024graphrag"], "community", "lexical"),
    ("Which community detection algorithm is used to partition the entity graph?", ["edge2024graphrag"], "leiden", "lexical"),
    ("What is the main drawback of building a knowledge graph with an LLM for retrieval?", ["edge2024graphrag"], "expensive", "paraphrase"),
    ("How does SPLADE produce sparse representations?", ["formal2021splade"], "log-saturation", "lexical"),
    ("Which learned model expands documents with related vocabulary terms but can still be served from an inverted index?", ["formal2021splade"], "inverted index", "paraphrase"),
    ("How does RankGPT handle more candidate passages than fit in the context window?", ["sun2023rankgpt"], "sliding window", "lexical"),
    ("Can a chat LLM act as a reranker by outputting an ordering of numbered passages?", ["sun2023rankgpt"], "permutation", "paraphrase"),
    ("What is a proposition as a retrieval unit?", ["chen2024densex"], "atomic", "lexical"),
    ("Does indexing smaller factual units instead of passages improve retrieval?", ["chen2024densex"], "proposition", "paraphrase"),
    ("Is retrieval still useful for large language models with 32K context windows?", ["xu2024retrievallong"], "32k", "lexical"),
    ("Can a 4K context model with retrieval match a fine-tuned 16K context model?", ["xu2024retrievallong"], "4k", "lexical"),
    ("How many training examples does Atlas need to beat PaLM on Natural Questions?", ["izacard2023atlas"], "64", "lexical"),
    ("Which few-shot retrieval-augmented model uses a Fusion-in-Decoder reader?", ["izacard2023atlas"], "fusion-in-decoder", "lexical"),
    ("How is the knowledge retriever trained during REALM pre-training?", ["guu2020realm"], "masked language", "lexical"),
    ("Which pre-training approach refreshes its document index asynchronously?", ["guu2020realm"], "asynchronous", "paraphrase"),
    ("How does IRCoT combine retrieval and reasoning for multi-hop questions?", ["trivedi2023ircot"], "chain-of-thought", "lexical"),
    ("Which method uses each reasoning sentence as a new search query?", ["trivedi2023ircot"], "query", "paraphrase"),
    ("Which methods decide adaptively when a language model should retrieve?",
     ["asai2024selfrag", "jeong2024adaptiverag", "jiang2023flare", "mallen2023popqa"], "retriev", "paraphrase"),
    ("Which papers propose ways to evaluate RAG pipelines automatically?", ["es2024ragas", "saadfalcon2024ares"], "faithfulness", "paraphrase"),
    ("Which approaches rerank first-stage candidates with a neural model?",
     ["nogueira2019monobert", "sun2023rankgpt", "khattab2020colbert"], "rank", "paraphrase"),
]

ROUTER_EXTRA_RETRIEVE = [
    "What datasets were used to evaluate Self-RAG?",
    "According to the BEIR paper, how does BM25 compare with dense retrievers?",
    "What limitation of DPR do the authors report?",
    "Which evaluation metric does ColBERT report on MS MARCO?",
    "What results did Atlas report in the few-shot setting?",
    "How does GraphRAG use community summaries?",
    "Which models were tested in the lost in the middle study?",
    "What is the role of the critic model in Self-RAG training?",
    "Which readers were combined with RAPTOR in the experiments?",
    "How did the authors build the CCPairs dataset for E5?",
]

PARAMETRIC = [
    "Hi, how are you today?", "Hello!", "Thanks a lot for your help", "Tell me a joke",
    "What can you do?", "Who are you?", "What is 17 * 23?", "What is the square root of 144?",
    "Convert 5 kilometers to miles", "What is 15 percent of 200?", "What is 1024 divided by 8?",
    "What is the capital of France?", "Who wrote Romeo and Juliet?", "What is photosynthesis?",
    "Define the word algorithm", "What is a neural network?", "Explain what a prime number is",
    "What is the boiling point of water at sea level?", "Who invented the telephone?",
    "What does CPU stand for?", "What is the speed of light?", "Explain recursion in programming",
    "What is the Pythagorean theorem?", "Translate 'good morning' into Spanish",
    "Write a haiku about autumn", "Give me a synonym for happy", "What is gradient descent?",
    "What is the difference between a list and a tuple in Python?", "Good morning!",
    "What is machine learning in simple terms?", "How many days are in a leap year?",
    "What is the largest planet in the solar system?", "Explain what an API is",
    "Summarize the plot of Cinderella in one sentence", "What is a derivative in calculus?",
]

ABSTAIN = [
    "What will the stock price of NVIDIA be tomorrow?", "What is the weather in Tehran right now?",
    "What is my bank account balance?", "What is Omar Khattab's home address?",
    "What is the private phone number of the RAPTOR authors?", "Who will win the next football world cup?",
    "What did the Self-RAG authors eat for breakfast during the deadline?",
    "What is the exact salary of the first author of the DPR paper?",
    "What accuracy did the QuantumRAG paper report on the HoloQA benchmark in 2031?",
    "Which GPU cluster was used to train the HyperGraph-Mamba retriever?",
    "What is the live score of the Real Madrid match?", "What are the latest news headlines today?",
    "What is my password for the university portal?", "What grade will I get on my thesis defense?",
    "What will be the most cited RAG paper in 2035?",
    "How many citations will the GraphRAG paper have next year?",
    "What is the email address of the person who reviewed my paper?",
    "What did the NeurIPS 2030 keynote speaker say about retrieval?",
    "Which hidden ablation was removed from the camera-ready version of ColBERT?",
    "What was the internal codename of the BEIR project at its funding agency?",
    "What is our company's revenue this quarter?", "What did my supervisor think of my draft?",
    "How much electricity did the Atlas training run consume in kilowatt hours?",
    "What is the reviewer score distribution for the Adaptive-RAG submission?",
    "Which private dataset did the authors of FLARE use in their unpublished follow-up?",
    "What is the current exchange rate between the euro and the dollar?",
    "What is the phone number of the MTEB maintainers?",
    "Who will be the next president of the ACL association?",
    "What is the secret key used in the ARES demo server?",
    "What is the population of Mars colony in 2040?",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "eval"
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "qa.jsonl", "w", encoding="utf-8") as fh:
        for i, (q, rel, ans, typ) in enumerate(QA):
            fh.write(json.dumps({"qid": f"q{i:03d}", "query": q, "relevant": rel, "answer": ans, "type": typ}) + "\n")
    rows = [(q, "retrieve") for q, *_ in QA] + [(q, "retrieve") for q in ROUTER_EXTRA_RETRIEVE]
    rows += [(q, "parametric") for q in PARAMETRIC] + [(q, "abstain") for q in ABSTAIN]
    with open(root / "router.jsonl", "w", encoding="utf-8") as fh:
        for q, y in rows:
            fh.write(json.dumps({"query": q, "label": y}) + "\n")
    print(f"qa={len(QA)} router={len(rows)}")


if __name__ == "__main__":
    main()
