Looking at the current evaluation setup for LongMemEval, can you confirm whether the system is able to correctly evaluate memory performance end-to-end?

Specifically, please clarify:
- Metric type — Is the evaluation using exact match, substring match, or LLM-as-judge? Which question types use which metric?
- Judge reliability — If using an LLM judge (GPT-4o or Claude), how consistent is it across the five question categories: single-session-user, single-session-assistant, multi-session, temporal-reasoning, knowledge-update, and abstention?
- Abstention handling — Does the current harness correctly detect _abs question IDs and switch to the unanswerable prompt path, or will abstention questions be scored with the wrong rubric?
- Coverage — Are all five question types represented in the current test run, or is the harness only hitting a subset?

Please confirm whether the pipeline as implemented would produce scores that are comparable to the paper's reported baselines, or whether there are gaps that would make the numbers not meaningful for comparison.