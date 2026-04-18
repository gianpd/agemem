# Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs

**Authors:** Mohammad Tavakoli, Alireza Salemi, Carrie Ye, Mohamed Abdalla, Hamed Zamani, J. Ross Mitchell  
**Affiliation:** University of Alberta, University of Massachusetts Amherst  
**arXiv:** 2510.27246 [cs.CL]  
**Published:** October 31, 2025 (v1), February 21, 2026 (v2)

---

## Abstract

Evaluating the abilities of large language models (LLMs) for tasks that require long-term memory and thus long-context reasoning, for example in conversational settings, is hampered by the existing benchmarks, which often lack narrative coherence, cover narrow domains, and only test simple recall-oriented tasks. This paper introduces a comprehensive solution to these challenges. First, we present a novel framework for automatically generating long (up to 10M tokens), coherent, and topically diverse conversations, accompanied by probing questions targeting a wide range of memory abilities. From this, we construct BEAM, a new benchmark comprising 100 conversations and 2,000 validated questions. Second, to enhance model performance, we propose LIGHT—a framework inspired by human cognition that equips LLMs with three complementary memory systems: a long-term episodic memory, a short-term working memory, and a scratchpad for accumulating salient facts. Our experiments on BEAM reveal that even LLMs with 1M token context windows (with and without retrieval-augmentation) struggle as dialogues lengthen. In contrast, LIGHT consistently improves performance across various models, achieving an average improvement of 3.5%-12.69% over the strongest baselines, depending on the backbone LLM. An ablation study further confirms the contribution of each memory component.

---

## 1. Introduction

Large language models (LLMs) have been deployed across diverse applications, including open-domain conversational agents, retrieval-augmented generation (RAG) for open-domain question answering and fact checking, long-document and code analysis, and scientific or legal research.

Many of these tasks demand models capable of processing long inputs, motivating LLMs such as Gemini with input windows of up to 1M tokens. Among these domains, conversational systems present an intuitive and critical need for extended context, as users often engage in protracted, multi-session dialogues that require consistent memory across lengthy interactions. This highlights the importance of evaluating how well LLMs can reason over and utilize long conversational histories.

While there are many prior efforts on studying and evaluating long-term memory of LLMs, existing benchmarks have fundamental limitations:
- Most extend conversation length by artificially concatenating short sessions of different users, producing dialogues with abrupt topic shifts and weak narrative coherence.
- Such construction artificially simplifies evaluation because distinct segments are easily separable, reducing the need for true long-range reasoning.
- These datasets typically target narrow domains—often limited to personal-life scenarios—leaving many real-world application areas underrepresented.
- They emphasize simple context recall, overlooking other critical memory abilities such as contradiction resolution, recognizing evolving information, and instruction following.

To address these limitations, this paper presents:
1. A framework for automatically generating long coherent conversations between a user and an AI assistant—scaling up to 10M tokens on diverse domains—with a set of probing questions designed to evaluate diverse memory abilities of any LLM on the generated dialogues.
2. The BEAM dataset: 100 diverse conversations ranging from 100K to 10M tokens each, accompanied by 2000 probing questions to evaluate the memory capabilities of LLMs.
3. The LIGHT framework: A method inspired by human cognitive science that integrates three complementary memories (episodic, working, and scratchpad) to improve LLM performance on long-context tasks.

---

## 2. BEAM: Benchmarking Memory Capabilities of LLMs

### 2.1 Problem Formulation

Let $\mathcal{D}=\{T_{i}\}_{i=1}^{|\mathcal{D}|}$ denote a collection of $|\mathcal{D}|$ conversations between users and a conversational agent $\pi$. Each conversation is represented as $\mathcal{T}=\{t_{i}\}_{i=1}^{|\mathcal{T}|}$, where $t_{i}\in\mathcal{T}$ corresponds to the $i$-th utterance (turn) in the dialogue.

The objective is to systematically evaluate a predefined set of memory abilities $\mathcal{M}$ exhibited by $\pi$ across conversations. For each memory ability $m\in\mathcal{M}$, we construct a probing dataset of size $N$, denoted as $\mathcal{Q}_{m}=\{(x_{i},y_{i})\}_{i=1}^{N}$, where $x_{i}$ is a probing question and $y_{i}$ is the corresponding ground-truth answer set.

Each probing question $(x,y)\in\mathcal{Q}_{m}$ is appended as the $(|\mathcal{T}|+1)$-th turn in the dialogue, and the system generates a response $\hat{y}=\pi(x;\mathcal{T})$ based on the conversation. The generated response is then evaluated using an ability-specific scoring function $\mu_{m}$, producing a performance score $s=\mu_{m}(x,y,\hat{y})$.

### 2.2 Benchmark Creation

We measure performance across **ten complementary memory abilities**:

| Ability | Description |
|---------|-------------|
| **Abstention** | Evaluates whether a model withholds answers when evidence is missing |
| **Contradiction Resolution** | Tests the capacity to detect and reconcile inconsistent statements across widely separated turns |
| **Event Ordering** | Assesses whether a model can recognize and reconstruct the sequence of evolving information |
| **Information Extraction** | Measures recall of entities and factual details in long histories |
| **Instruction Following** | Examines sustained adherence to user-specified constraints over long contexts |
| **Information Update** | Evaluates revising stored facts as new ones appear |
| **Multi-hop Reasoning** | Probes inference that integrates evidence across multiple, non-adjacent dialogue segments |
| **Preference Following** | Captures personalized responses that adapt to evolving preferences |
| **Summarization** | Assesses the ability to abstract and compress dialogue content |
| **Temporal Reasoning** | Tests reasoning about explicit and implicit time relations |

#### 2.2.1 Conversation Plan Generation

A **conversation plan** serves as the scaffold for each dialogue, providing a coherent storyline that unfolds chronologically. Each plan is generated using an LLM based on seed information, including:
- Conversation domain
- Title and theme
- Subtopics outlining specific topics
- Narratives defining evolving aspects (e.g., career progression, goals)
- User profile with attributes (name, age, gender, location, profession, personality traits from MBTI)
- Relationship graph linking the user to family, friends, and acquaintances
- Explicit timeline specifying the span of the conversation

For 10M-token conversations, we create **ten interlocking plans** forming a coherent longer narrative using two strategies:
- **Sequential Expansion:** The global seed defines the initial point; subsequent seeds represent successive events
- **Hierarchical Decomposition:** The main seed is decomposed into ten sub-seeds, each representing a distinct topical and temporal segment

#### 2.2.2 User Utterance Generation

User utterances are synthesized from sub-plans. Each sub-plan contains $M$ bullet points, which are divided sequentially into $K$ contiguous batches of equal size. For each batch, the LLM generates $I$ user questions, ensuring coherence and continuity across extended conversations.

#### 2.2.3 Assistant Utterance Generation

Assistant-side responses are generated iteratively in a role-playing setup with two interaction-control modules:
- **Question-detection module:** Identifies whether an assistant response includes a query requiring a user reply
- **Follow-up detection module:** Determines when the user would naturally pose a clarifying or elaborative question

These mechanisms produce conversations with interactive, bidirectional behavior beyond simple turn-taking.

### 2.3 Probing Questions Generation

The pipeline combines automated synthesis with human validation:
1. An LLM produces candidate probes derived from both the conversation plan and chat
2. Each probe targets a specific ability, is grounded in dialogue turns, and includes explicit provenance
3. Human evaluators review candidates and select valid questions

For 10M-token dialogues, candidate selection and synthesis are performed with a sliding window across the ten interlocking plans.

### 2.4 Evaluation

We evaluate LLMs using **nugget evaluation**, a common approach for long-form text assessment. Each probing question is manually validated, and rubric nuggets are derived. A nugget is an atomic, self-contained criterion that a system response must satisfy.

System responses are scored against these nuggets by an LLM judge, which assigns:
- 0 (unsatisfied)
- 0.5 (partially satisfied)
- 1 (fully satisfied)

Scores are averaged across nuggets to produce ability-level metrics. For event ordering, we use the **Kendall tau-b coefficient**, which considers both order and presence.

---

## 3. LIGHT: Improving Memory Capabilities of LLMs

Inspired by research in human cognitive science, humans employ two primary mechanisms for remembering and using knowledge:
- **Episodic memory:** The ability to recall specific personal experiences along with their context
- **Working memory:** The capacity to retain and manipulate information about recent events over short periods
- **Scratchpad:** An external record that supports long-term recall and later retrieval

### Overview

Given a question $x$ about a conversation $\mathcal{T}=\{t_{i}\}_{i=1}^{|\mathcal{T}|}$, the LIGHT framework:

1. **Episodic Retrieval:** Queries a retrieval model $R$ to obtain $k$ relevant segments from $\mathcal{T}$:
   $$E=R(x,k,\mathcal{T})$$

2. **Working Memory:** Selects the most recent $z$ dialogue pairs:
   $$W=\{t_{|\mathcal{T}|-i}\}_{i=0}^{z}$$

3. **Scratchpad:** Uses a pre-constructed scratchpad $S_{|\mathcal{T}|}$ containing up to $m$ salient notes. A filtering function $f$ retains only items pertinent to $x$:
   $$S_{x}=f(S_{|\mathcal{T}|},x)$$

4. **Response Generation:** The LLM $\pi$ generates the answer by conditioning on all three memory components:
   $$y=\pi(x,E,W,S_{x})$$

### 3.1 Retrieval from the Conversation

**Indexing:** After each user–assistant turn, we apply Qwen2.5-32B-AWQ to extract key–value pairs and a summary of the interaction. These are embedded using BAAI/bge-small-en-v1.5 and stored in a vector database.

**Retrieval:** The question $x$ is embedded and compared against stored keys, returning the original dialogue segments corresponding to the top $k$ nearest neighbors.

### 3.2 Scratchpad Formation and Utilization

**Construction:** For each dialogue pair, we extract salient content and iteratively merge with earlier versions. Once content exceeds a 30K-token threshold, it is compressed into a 15K-token summary.

**Filtering:** During inference, the scratchpad is divided into semantically coherent chunks using semantic chunking. Each chunk is evaluated for relevance, and only relevant chunks are retained.

---

## 4. Experiments

### 4.1 Experimental Setup

**Baselines:**
- **Long-context LLMs:** GPT-4.1-nano, Gemini-2.0-flash (both 1M context), Qwen2.5-32B-AWQ, Llama-4-Maverick-fp8
- **RAG:** Each user–assistant turn pair treated as a document, embedded and stored in FAISS

**Inference Setup:**
- Nucleus sampling with temperature 0 (except for generation tasks: temperature 0.1)
- Open-source LLMs served via VLLM
- FAISS as vector database
- BAAI/bge-small-en-v1.5 for dense retrieval

### 4.2 Empirical Findings

#### Main Results

Across all four conversation lengths (100K–10M tokens), LIGHT consistently outperforms both long-context LLMs and RAG baselines:

| Length | Model | Vanilla | RAG | LIGHT | Improvement |
|--------|-------|---------|-----|-------|-------------|
| 100K | Llama-4-Maverick | 0.240 | 0.323 | **0.358** | +49.1% |
| 100K | GPT-4.1-nano | 0.239 | 0.309 | **0.345** | +44.3% |
| 1M | GPT-4.1-nano | 0.191 | 0.302 | **0.336** | +75.9% |
| 1M | Qwen2.5-32B | 0.193 | 0.285 | **0.309** | +60.1% |
| 10M | Llama-4-Maverick | 0.104 | 0.249 | **0.266** | +155.7% |
| 10M | GPT-4.1-nano | 0.109 | 0.218 | **0.226** | +107.3% |

**Key observations:**
- Benefits grow with context length
- At 10M tokens (where no baseline natively supports full context), improvements are dramatic
- Largest relative gains in: summarization (+160.6%), multi-hop reasoning (+27.2%), preference following (+76.5%)
- All methods perform strongest in abstention and weakest in contradiction resolution

#### Ablation Study

Removing any component reduces performance, with effects growing as context length increases:

| Component | 100K | 500K | 1M | 10M |
|-----------|------|------|-----|-----|
| Retrieval | 0% | -1.1% | -2.2% | **-8.5%** |
| Scratchpad | -1.1% | -1.5% | -2.0% | **-3.7%** |
| Working Memory | -1.6% | +0.2% | +0.3% | **-5.7%** |
| Noise Filtering | -2.2% | -1.8% | -2.5% | **-8.3%** |

At 10M tokens, all components are essential.

#### Effect of Retrieval Budget

Performance improves when increasing $K$ from 5 to 15, with best results at $K=15$:
- 100K: +7.39%
- 500K: +10.75%
- 1M: +6.79%
- 10M: +6.3%

Increasing to $K=20$ slightly degrades performance due to noisy context.

#### Human Evaluation

Three dimensions rated on 5-point Likert scale:
- **Coherence and Flow:** 4.53
- **Realism:** 4.57
- **Complexity and Depth:** 4.64

---

## 5. Related Work

### Context Window Expansion

Context windows have expanded from 512–2K tokens (GPT-2/3) to 128K–1M (Claude-3, GPT-4-Turbo, Gemini 2.0) and even 10M (Llama 4), driven by:
- Efficient attention (sparse, linear, memory-optimized kernels)
- Improved positional encodings (relative, rotary with scaling, ALiBi)
- Long-context training strategies (continued-training, curriculum learning)
- Inference optimizations (paged attention, KV-cache compression, distributed attention)

### External Memory Mechanisms

Beyond expanding context windows, models incorporate:
- Recurrence and compression (Transformer-XL, Compressive Transformer)
- State-space architectures (RWKV, Mamba, Hyena)
- External memory modules (Memformer, RETRO, RMT)
- Context summarization (AutoCompressor)
- Retrieval-augmented generation (REALM, RAG, HippoRAG)

### Existing Benchmarks

Prior benchmarks (DialSim, MSC, LoCoMo, MemoryBank, DuLeMon, PerLTQA, LongMemEval, MemBench) evaluate recall, temporal reasoning, and multi-session reasoning but:
- Span narrow domains
- Exhibit shallow dependencies
- Concatenate separate user sessions to simulate long context, reducing realism

BEAM instead scales to 10M tokens across diverse topics and introduces new tasks (contradiction resolution, event ordering, instruction following), generating coherent, single-user conversations that preserve narrative continuity.

---

## 6. Conclusion

This paper addresses the shortcomings of existing benchmarks for evaluating long-term memory in conversational systems. We introduce:

1. **BEAM:** A scalable framework to generate long, coherent dialogues (up to 10M tokens) with diverse memory probes
2. **LIGHT:** A cognitive-inspired framework combining episodic, working, and scratchpad memories

Our experiments show that while standard LLMs' performance degrades over long contexts, LIGHT provides substantial improvements, boosting memory performance by an average of 3.5%-12.69%. By offering a more robust evaluation and an effective memory enhancement technique, this work helps the development of more reliable long-context conversational systems.

**Code, data, and evaluation scripts:** https://github.com/mohammadtavakoli78/BEAM

---

## Key Takeaways for AgeMem

1. **Verification is critical:** The paper emphasizes human validation of probing questions and nugget-based evaluation—aligning with AgeMem's validation framework
2. **Structured memory matters:** LIGHT's three-tier approach (episodic, working, scratchpad) mirrors AgeMem's STM/LTM architecture
3. **Scalability challenges:** Even 1M-token context windows struggle at 10M tokens, validating AgeMem's focus on retrieval-based memory rather than raw context
4. **Ablation proves value:** Each memory component contributes measurably, supporting AgeMem's hybrid scoring formula
5. **Domain diversity:** BEAM's multi-domain approach highlights the need for flexible memory systems that work across contexts

This paper provides strong empirical evidence that **structured, multi-tier memory systems outperform raw context windows**—a core thesis of AgeMem's design.
