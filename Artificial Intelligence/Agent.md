# I. Agent

# II. Agentic Engineering

Agentic Engineering is the discipline of designing, configuring, operating, and evaluating AI agents that can perform tasks through reasoning, tool use, context management, and iterative execution. 

A modern AI agent environment can be divided into three implementation levels.

|Level|Description|Examples|
|:----|:----------|:-------|
|Native|Capabilities provided by an existing AI platform|ChatGPT, Codex, Claude Code|
|Custom|User-defined extensions and configurations|AGENTS.md, Skills, MCP, Hooks|
|Extended|Independently developed agent infrastructure|Custom Harness, Orchestrator, Memory System|

The fundamental principle is to reuse existing agent infrastructure whenever possible and introduce additional complexity only when necessary.

## II.i. System Architecture

### II.i.A. General AI Agent Architecture

* User/Application: Objectives, Requirements, Constraints
* Interface Layer: Chat UI, CLI, IDE. API
* Agent Harness: Agent Runtime & Execution Loop
  * Reason > Act > Observe > Repeat
    * Instructions: Prompts, AGENTS.md
    * Context Engineering: Retrieval, Compaction
    * Memory & State: History, Checkpoints
    * Capabilities: Tools, Skills, MCP
    * Orchestration: Planning, Routing
    * Security & Control: Sandbox, Permissions
    * Evaluation: Tests, Evals
    * Observability: Logs, Traces
* Model Layer: GPT, Claude, Gemini, Grok, Open-weight Models
* External Resources - Accessed through the Harness
  * Git, Filesystem, Database, Web, External APIs, Shell

### II.i.B. Fundamental Concepts

Model: A machine learning model that processes inputs and generates predictions or responses.
AI Agent: A system that uses a model to reason, select actions, interact with tools, and pursue an objective.
Agent Harness: The surrounding infrastructure that manages context, execution, tools, permissions, state, and feedback.
Agent Runtime: The execution environment responsible for running an agent and its operations.
Agent Loop: The iterative cycle of model inference, action execution, observation, and subsequent reasoning.
Interface: The interaction layer between users or applications and an agent.
Agent Framework: A reusable software framework for building and coordinating agents.
Agent Application: A complete product integrating models, agents, infrastructure, and user interfaces.

Codex is not simply an LLM. It is an agent system that combines models with an execution harness, development tools, context management, and security controls. OpenAI's Codex harness powers multiple interfaces, including its CLI, IDE extension, and desktop application.

## II.ii. Core Components

### II.ii.A. Instruction Engineering

Instruction Engineering defines how an agent should behave and operate.

|Component|Purpose|Typical Implementation|
|:--------|:------|:---------------------|
|System Prompt|Defines foundational behavior|System message|
|Developer Prompt|Defines application-specific constraints|Developer message|
|User Prompt|Defines the immediate objective|User message|
|Global Instructions|Defines reusable user-level preferences|Global AGENTS.md|
|Project Instructions|Defines repository-specific rules|Project AGENTS.md|
|Persona|Defines an optional specialized role|Agent definition|
|Prompt Template|Standardizes recurring requests|Markdown or template files|

---

### Reference
- OpenAI Codex as a Platform: Build on the Open Agent Harness, https://developers.openai.com/blog/codex-as-a-platform?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Codex Open-Source Repository, https://github.com/openai/codex?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Codex App Server, https://developers.openai.com/codex/app-server?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Agents SDK: Running Agents, https://developers.openai.com/api/docs/guides/agents/running-agents?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Run Long-Horizon Tasks with Codex, https://developers.openai.com/blog/run-long-horizon-tasks-with-codex?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Model Spec, https://model-spec.openai.com/?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Custom Instructions with AGENTS.md, https://developers.openai.com/codex/guides/agents-md?utm_source=chatgpt.com, 2026-12-22-Tue.
- AGENTS.md Open Standard, https://agents.md/?utm_source=chatgpt.com, 2026-12-22-Tue.
- OpenAI Rethinking Skills and Prompts for GPT-6 Astra, https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra?utm_source=chatgpt.com, 2026-12-22-Tue.
