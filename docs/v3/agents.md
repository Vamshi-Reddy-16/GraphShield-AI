# Governed investigation workflows

The offline agent studio is deterministic orchestration, not an LLM. Its fixed
agents coordinate graph context, trusted model inference, local retrieval and
dataset-governance checks. Each trace is bounded to six steps and contains
agent status, evidence references and limitations.

No agent can execute shell commands, arbitrary SQL/Cypher, network requests,
filesystem operations or financial transactions. Unavailable model evidence
or missing retrieval evidence routes the workflow to the human-review gate.
