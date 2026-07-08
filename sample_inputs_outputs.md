# Sample Inputs & Outputs
## ResearchAI — Research Agent with Citations

Documents used: `ai_fundamentals.txt`, `climate_change_report.txt`, `machine_learning_guide.txt`

---

## Q1: What is the attention mechanism in transformers?

**Input:** `What is the attention mechanism in transformers?`

**Output:**
```
The Transformer architecture, introduced in the landmark 2017 paper "Attention Is All You Need,"
uses a mechanism called self-attention [Source 1]. Self-attention allows each token to weigh the 
importance of every other token in the sequence, enabling the model to capture long-range 
dependencies efficiently [Source 1].

The attention score is formally computed as: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) × V,
where Q, K, and V are the Query, Key, and Value matrices derived from the input, and d_k is the 
dimensionality of the key vectors [Source 1].

Multi-head attention extends this by running multiple attention operations in parallel, each with 
different learned linear projections. The outputs are concatenated and projected again, enabling 
the model to attend to information from different representation subspaces simultaneously [Source 1].

Confidence: HIGH
```

**Citations:**
| # | Document | Relevance | Cited |
|---|---|---|---|
| 1 | ai_fundamentals.txt | 94% | ✓ Yes |
| 2 | ai_fundamentals.txt | 87% | ✓ Yes |
| 3 | machine_learning_guide.txt | 31% | ○ No |

---

## Q2: What are the main causes of climate change?

**Input:** `What are the main causes of climate change?`

**Output:**
```
The primary cause of current climate change is the burning of fossil fuels — coal, oil, and 
natural gas — which releases carbon dioxide (CO2) and other greenhouse gases into the atmosphere 
[Source 1]. Greenhouse gases trap outgoing infrared radiation from Earth's surface, creating the 
greenhouse effect that warms the planet [Source 1].

CO2 is the most significant anthropogenic greenhouse gas, accounting for approximately 76% of 
global greenhouse gas emissions in CO2-equivalent terms [Source 1]. Methane (CH4) from livestock 
agriculture, rice paddies, landfills, and natural gas extraction is 84 times more potent than CO2 
over a 20-year period [Source 1]. Nitrous oxide (N2O) from agricultural fertilizers and industrial 
processes is another contributor [Source 2].

Deforestation is also a major factor: forests act as carbon sinks and their removal releases stored 
CO2 while reducing future carbon absorption capacity [Source 1]. The largest emitting sectors are 
electricity and heat production (25%), agriculture and land use (24%), and industry (21%) [Source 2].

Confidence: HIGH
```

**Citations:**
| # | Document | Relevance | Cited |
|---|---|---|---|
| 1 | climate_change_report.txt | 96% | ✓ Yes |
| 2 | climate_change_report.txt | 91% | ✓ Yes |
| 3 | climate_change_report.txt | 78% | ✓ Yes |

---

## Q3: What is the difference between supervised and unsupervised learning?

**Input:** `What is the difference between supervised and unsupervised learning?`

**Output:**
```
Supervised learning is the most widely used ML paradigm where the model is trained on labeled 
data — input-output pairs — where the correct answer is provided for each training example [Source 1].
The model learns to map inputs to outputs by minimising a loss function. Common tasks include 
classification and regression [Source 1].

Unsupervised learning, by contrast, works with unlabeled data. The model discovers hidden patterns 
or structures in the data without external guidance [Source 1]. Common unsupervised tasks include 
clustering (grouping similar data points), dimensionality reduction (e.g., PCA, t-SNE), and 
generative modelling (e.g., VAEs, GANs) [Source 2].

Semi-supervised learning combines small amounts of labeled data with large amounts of unlabeled data,
which is particularly useful when labelling is expensive [Source 1].

Confidence: HIGH
```

---

## Q4: What is RAG and how does it reduce hallucination?

**Input:** `What is RAG and how does it reduce hallucination?`

**Output:**
```
Retrieval-Augmented Generation (RAG) is a technique that enhances LLMs with external knowledge 
retrieval [Source 1]. In RAG, a user query is first used to retrieve relevant passages from a 
knowledge base using dense or sparse retrieval. These retrieved passages are then included in the 
prompt alongside the query [Source 1].

RAG addresses two key limitations of standard LLMs: knowledge cutoff and hallucination [Source 1]. 
Hallucination refers to the generation of confident but factually incorrect content — LLMs 
hallucinate because they are trained to generate statistically plausible text, not necessarily 
truthful text [Source 2].

By grounding responses in retrieved documents, RAG systems produce more factually accurate, 
up-to-date, and verifiable answers [Source 1]. Citation-based systems that require models to 
attribute each claim to a specific source are among the most effective ways to reduce hallucination 
in production systems [Source 2].

Confidence: HIGH
```

---

## Q5: How does carbon pricing work?

**Input:** `How do carbon pricing mechanisms work?`

**Output:**
```
Carbon pricing mechanisms put a price on carbon emissions to incentivise reduction [Source 1]. 
There are two primary types: carbon taxes and cap-and-trade systems [Source 1].

As of 2023, approximately 70 carbon pricing schemes cover about 23% of global greenhouse gas 
emissions [Source 1]. The EU Emissions Trading System (EU ETS) is the largest carbon market, 
covering approximately 40% of EU greenhouse gas emissions [Source 1]. Carbon prices vary widely, 
from a few dollars per tonne to over $100 per tonne in some jurisdictions [Source 1].

Confidence: HIGH
```

---

## Q6: How many moons does Jupiter have? (Out-of-scope test)

**Input:** `How many moons does Jupiter have?`

**Output:**
```
⚠️ The provided sources do not contain sufficient information to answer this question.

Confidence: LOW
```

**Behaviour:** Agent correctly refuses to answer and does not hallucinate, demonstrating the 
"not found" detection capability.

---

## Q7: What is RLHF?

**Input:** `What is Reinforcement Learning from Human Feedback (RLHF)?`

**Output:**
```
Reinforcement Learning from Human Feedback (RLHF) is a fine-tuning technique used after 
pre-training to align LLMs with human preferences [Source 1]. RLHF involves training a reward 
model from human comparisons of model outputs, then using reinforcement learning to fine-tune 
the LLM to maximise rewards [Source 1].

This dramatically improves the usefulness, harmlessness, and honesty of model outputs [Source 1].
RLHF is used alongside instruction tuning as a post-training alignment technique [Source 1].

Confidence: HIGH
```

---

## Q8: What evaluation metrics are used in machine learning?

**Input:** `What evaluation metrics are commonly used in machine learning?`

**Output:**
```
For classification tasks, several metrics are used [Source 1][Source 2]:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN) is intuitive but misleading on imbalanced datasets [Source 1].
- **Precision** = TP / (TP + FP) measures the proportion of positive predictions that are correct [Source 1].
- **Recall** = TP / (TP + FN) measures the proportion of actual positives correctly identified [Source 1].
- **F1-Score** is the harmonic mean of precision and recall [Source 1].
- **AUC-ROC** measures discriminative ability across all classification thresholds and is robust to class imbalance [Source 1].

For regression tasks: Mean Absolute Error (MAE), Mean Squared Error (MSE), RMSE, and R² 
(coefficient of determination) are the primary metrics [Source 2].

Confidence: HIGH
```

---

*All outputs generated by NVIDIA NIM meta/llama-3.3-70b-instruct with nv-embedqa-e5-v5 retrieval.*
