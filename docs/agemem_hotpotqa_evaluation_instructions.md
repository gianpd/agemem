# AgeMem HotpotQA Evaluation Script Generation Instructions

## Overview

This document provides instructions for generating an evaluation script to test AgeMem's memory and retrieval capabilities using the HotpotQA dataset. HotpotQA is a multi-hop question answering dataset that requires reasoning over multiple documents.

## Dataset Information

### Available Files

1. **Training Set**
   - URL: `http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json`
   - Purpose: Training data with full context and answers

2. **Development Set (Distractor Setting)**
   - URL: `http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json`
   - Purpose: Development with gold paragraphs included

3. **Development Set (FullWiki Setting)**
   - URL: `http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json`
   - Purpose: Development with top 10 retrieved paragraphs (no gold paragraphs)
   - Note: Gold paragraphs may or may not be present due to basic IR system

4. **Test Set (FullWiki Setting)**
   - URL: `http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_test_fullwiki_v1.json`
   - Purpose: Final evaluation without answers
   - Note: Submit predictions to evaluation server

## Evaluation Script Requirements

### Core Components

The evaluation script must include:

1. **Data Loading Module**
   - Load JSON files from HotpotQA dataset
   - Parse question, context, answer, and supporting facts fields
   - Handle both distractor and fullwiki settings

2. **AgeMem Integration**
   - Initialize AgeMem memory system
   - Store context paragraphs in memory
   - Query memory for relevant information
   - Track memory retrieval accuracy

3. **Question Processing**
   - Parse multi-hop questions
   - Extract entities and relations
   - Generate memory queries from questions

4. **Answer Generation**
   - Retrieve relevant context from AgeMem
   - Generate answers based on retrieved information
   - Identify supporting facts from memory

5. **Evaluation Metrics**
   - **EM (Exact Match)**: Exact match with gold answer
   - **F1 Score**: Token-level F1 between predicted and gold answer
   - **Supporting Facts F1**: Accuracy of identified supporting facts
   - **Memory Retrieval Accuracy**: How often correct paragraphs are retrieved
   - **Multi-hop Success Rate**: Success on questions requiring multiple hops

### Script Structure

```
agemem_hotpotqa_eval/
├── config.py              # Configuration parameters
├── data_loader.py         # HotpotQA data loading
├── agemem_interface.py    # AgeMem integration
├── evaluator.py           # Evaluation metrics
├── main.py                # Main evaluation script
└── requirements.txt       # Dependencies
```

### Configuration Parameters

```python
# config.py
DATA_PATHS = {
    'train': 'hotpot_train_v1.1.json',
    'dev_distractor': 'hotpot_dev_distractor_v1.json',
    'dev_fullwiki': 'hotpot_dev_fullwiki_v1.json',
    'test_fullwiki': 'hotpot_test_fullwiki_v1.json'
}

EVAL_SETTINGS = {
    'setting': 'fullwiki',  # or 'distractor'
    'split': 'dev',         # or 'test'
    'batch_size': 32,
    'max_context_length': 4096,
    'memory_capacity': 1000000  # tokens
}

METRICS = {
    'exact_match': True,
    'f1_score': True,
    'supporting_facts': True,
    'memory_retrieval': True
}
```

### AgeMem-Specific Evaluation

The script should specifically test:

1. **Memory Persistence**
   - Can AgeMem store all context paragraphs?
   - Memory retention over multiple queries

2. **Retrieval Accuracy**
   - Precision@K for paragraph retrieval
   - Recall of gold paragraphs in retrieved set

3. **Multi-hop Reasoning**
   - Success rate on 2-hop vs 3-hop questions
   - Ability to chain memory retrievals

4. **Context Window Management**
   - Performance with varying context sizes
   - Memory compression effectiveness

5. **Comparison Baselines**
   - Compare against simple retrieval (top-K)
   - Compare against full context attention

### Output Format

The evaluation script should produce:

1. **Results JSON**
   ```json
   {
     "setting": "fullwiki",
     "split": "dev",
     "metrics": {
       "exact_match": 0.XX,
       "f1_score": 0.XX,
       "supporting_facts_f1": 0.XX,
       "memory_retrieval_precision": 0.XX,
       "memory_retrieval_recall": 0.XX
     },
     "per_hop_breakdown": {
       "2_hop": {"em": 0.XX, "f1": 0.XX},
       "3_hop": {"em": 0.XX, "f1": 0.XX}
     }
   }
   ```

2. **Detailed Logs**
   - Per-question results
   - Memory usage statistics
   - Retrieval latency metrics

3. **Error Analysis**
   - Common failure modes
   - Questions where memory retrieval failed
   - Context length impact analysis

## Implementation Instructions for LLM

When generating the evaluation script:

1. **Use Python 3.9+** with type hints
2. **Include comprehensive error handling** for data loading and memory operations
3. **Add logging** at INFO level for progress tracking
4. **Make it modular** for easy extension to other datasets
5. **Include unit tests** for each component
6. **Add documentation** with docstrings for all functions
7. **Support both settings** (distractor and fullwiki) via configuration
8. **Include a CLI interface** for easy execution

## Execution Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

# Run evaluation
python main.py --setting fullwiki --split dev --data_path hotpot_dev_fullwiki_v1.json

# Generate report
python main.py --generate_report --output results.json
```

## Expected Deliverables

1. Complete Python evaluation script
2. Configuration file with all parameters
3. Requirements.txt with dependencies
4. README with usage instructions
5. Sample output showing expected results format
6. Unit tests for core components

## Notes

- The fullwiki setting is recommended for testing AgeMem's retrieval capabilities
- Consider using your own IR system to replace paragraphs in fullwiki files
- Memory metrics should be tracked separately from QA metrics
- The script should be extensible for other memory benchmarks (BEAM, LongMemEval)
