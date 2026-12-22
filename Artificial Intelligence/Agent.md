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

|Concept|Definition|
|:------|:---------|
|Model|A machine learning model that processes inputs and generates predictions or responses.|
|AI Agent|A system that uses a model to reason, select actions, interact with tools, and pursue an objective.|
|Agent Harness|The surrounding infrastructure that manages context, execution, tools, permissions, state, and feedback.|
|Agent Runtime|The execution environment responsible for running an agent and its operations.|
|Agent Loop|The iterative cycle of model inference, action execution, observation, and subsequent reasoning.|
|Interface|The interaction layer between users or applications and an agent.|
|Agent Framework|A reusable software framework for building and coordinating agents.|
|Agent Application|A complete product integrating models, agents, infrastructure, and user interfaces.|

### II.i.C. [Example: Codex](https://developers.openai.com/blog/codex-as-a-platform?site_locale=en)
Codex is not simply an LLM. It is an agent system that combines models with an execution harness, development tools, context management, and security controls.

OpenAI's Codex harness powers multiple interfaces, including its CLI, IDE extension, and desktop application.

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

### II.ii.B. Context Engineering

Context Engineering concerns the selection, organization, and delivery of information to the model at inference time.

|Component|Definition|
|:--------|:---------|
|Context|Information available to the model for a particular inference.|
|Context Window|The maximum supported context size of the model.|
|Context Assembly|Combining relevant instructions, messages, files, and tool results.|
|Context Retrieval|Selecting relevant information from external storage.|
|RAG|Retrieval-Augmented Generation; supplying retrieved knowledge to a model to improve its output.|
|Compaction|Reducing accumulated context while retaining information needed to continue the task.|
|Context Budget|The amount of context allocated to different information sources.|
|Context Isolation|Separating information between tasks, projects, or agents.|
|Progressive Disclosure|Loading detailed information only when it becomes relevant.|

* System & Developer Instructions
* User Request
* Project Instructions
* Relevant Memory
* Selected Skills
* Tool Results
* > Context Manager: Retrieve, Filter, Prioritize, Compact
* > Model Input Context: Bounded by the available context window

### II.ii.C. Memory and State Management

|Component|Definition|
|:--------|:---------|
|Working Memory|Temporary information needed for the current task.|
|Episodic Memory|Records of previous interactions and experiences.|
|Semantic Memory|Persisted facts, concepts, and knowledge.|
|Procedural Memory|Reusable knowledge about how to perform tasks.|
|Persistent Memory|Information stored beyond a single interaction or execution.|
|Project State|The current status, progress, and outstanding work of a project.|
|Thread|The logical identity and history of a conversation or task sequence.|
|Session|A unit of interaction or execution state.|
|Turn|A cycle of interaction within a conversation or session.|
|Run|An individual invocation or execution of an agent workflow.|
|Checkpoint|Persisted information sufficient to restore or continue execution.|
|Artifact|A generated deliverable, such as code, a document, or a report.|

Thread, Session, and Context

* Thread T-001: Stable Logical Identity
  * Session S-001: Initial execution; Context v1 > v2
  * Session S-002: Resumed execution; Context v3 > v4

A preserved thread identity can be associated with multiple execution sessions and changing context representations. 

Important principles:
- Identity is independent of content.
- Context can change without changing the thread ID.
- Compaction does not necessarily create a new thread or session.
- Persistent conversation history is not the same as the model's current context.
- Thread and Session terminology varies across platforms and APIs.

### II.ii.D. Capability Engineering

Capability Engineering extends the range of tasks an agent can perform.

|Component|Definition|Example|
|:--------|:---------|:------|
|Tool|An executable capability available to an agent.|Shell, Python, web search|
|Function Calling|A mechanism through which a model requests execution of a defined function.|JSON Schema-based function call|
|Skill|A reusable package of procedural instructions and supporting resources.|Code review skill|
|MCP|An open protocol connecting AI applications to external capabilities and data.|GitHub MCP Server|
|Plugin|A packaged extension that adds or distributes capabilities.|Research plugin|
|Connector|An integration with an external application or data source.|Google Drive|
|Subagent|A separately configured or delegated agent responsible for a specific task.|Independent code reviewer|

Relationship between Instructions, Skills, Tools, and MCP:
* AGENTS.md
  * What rules should the agent follow?
  * Follow project conventions.
* SKILL.md
  * How should the agent perform a task?
  * Follow a structured code-review procedure.
* Tool
  * What action can the agent execute?
  * Read a file or run a test.
* MCP
  * How can external capabilities be connected?
  * Expose repository operations through an MCP server.

Agent Skills Structure:
```Bash
code-review/
├── SKILL.md
├── scripts/
│   └── validate.py
├── references/
│   └── review-guidelines.md
└── assets/
    └── report-template.md
```

SKILL.md:
```Bash
---
name: code-review
description: Review software changes for correctness, security, and maintainability.
---

# Code Review

## Procedure

1. Inspect the relevant changes.
2. Compare implementation against requirements.
3. Identify defects and potential regressions.
4. Execute relevant tests when available.
5. Report findings with reproducible evidence.

## Output

- Summary
- Findings
- Severity
- Test results
- Remaining risks
```

[The Agent Skills specification requires a SKILL.md file containing YAML frontmatter with at least name and description. Scripts, references, and assets are optional.](https://agentskills.io/specification)

### II.ii.E. Execution and Orchestration

|Component|Definition|
|:--------|:---------|
|Agent Runtime|Manages the execution lifecycle of an agent.|
|Agent Loop|Repeatedly performs inference, actions, and observations until a stopping condition.|
|Orchestrator|Coordinates tasks, agents, dependencies, and execution order.|
|Model Router|Selects a model based on task requirements, capability, cost, or latency.|
|Scheduler|Starts tasks according to time-based or event-based conditions.|
|Task Queue|Stores pending work for execution.|
|Worker|Executes assigned tasks.|
|Handoff|Transfers task responsibility or relevant context to another agent.|
|Parallel Execution|Executes independent tasks concurrently.|
|Sandbox|Restricts the resources an executing agent or process can access.|

Common Orchestration Patterns
* Single Agent: One agent manages the complete task.
  * Request > Agent
* Sequential: Each stage consumes the preceding result.
  * Agent 1 > Agent 2 > Agent 3
* Parallel: Independent tasks execute concurrently.
  * Task Split > A1 & A2 & A3 > Aggregate
* Supervisor: A coordinator dynamically delegates tasks.
  * Orchestrator > A1 & A2

### II.ii.F. Security and Control

### II.ii.G. Evaluation and Observability

## II.iii. Directory Structure and Configuration

### II.iii.A. Configuration Scope

### II.iii.B. Native Codex — User-Level Configuration

### II.iii.C. Native Codex — Project-Level Configuration

### II.iii.D. Cross-Vendor Configuration

|Component|Codex|Claude Code|Gemini CLI|
|:-------:|:---:|:---------:|:--------:|
|Global Instructions|~/.codex/AGENTS.md|~/.claude/CLAUDE.md|~/.gemini/GEMINI.md|
|Project Instructions|AGENTS.md|CLAUDE.md or AGENTS.md|GEMINI.md|
|Global Configuration|~/.codex/config.toml|~/.claude/settings.json|~/.gemini/settings.json|
|Project Configuration|.codex/config.toml|.claude/settings.json|.gemini/settings.json|
|Project Skills|.agents/skills/|.claude/skills/|.agents/skills/ or .gemini/skills/|
|Skill Format|SKILL.md|SKILL.md|SKILL.md|
|MCP Integration|Supported|Supported|Supported|
|Hooks|Supported|Supported|Supported|

### II.iii.E. Custom Agent Application Structure

## II.iv. AGENTS.md Design

### II.iv.A. Definition

### II.iv.B. Comparison with Related Files

### II.iv.C. Instruction Scope and Precedence

### II.iv.D. Recommended Sections

### II.iv.E. Global AGENTS.md Template

### II.iv.F. Project AGENTS.md Template

### II.iv.G. Best Practices and Anti-Patterns

### II.v. Implementation Levels

### II.vi. Summary and Cheat Sheet

|Engineering Discipline|Fundamental Question|Primary Components|
|:---------------------|:-------------------|:-----------------|
|Prompt Engineering|What should the model do?|Prompts, templates|
|Instruction Engineering|What rules should the agent follow?|AGENTS.md, policies|
|Context Engineering|What information should the model receive?|Retrieval, compaction|
|Memory Engineering|What should the system retain?|Memory, state, storage|
|Skill Engineering|How should recurring tasks be performed?|SKILL.md, references|
|Tool Engineering|What can the agent execute?|Functions, APIs, MCP|
|Workflow Engineering|In what order should tasks proceed?|Workflows, dependencies|
|Orchestration Engineering|Who or what should perform each task?|Routing, delegation|
|Harness Engineering|How should agent execution be supported and controlled?|Runtime, tools, context, permissions, feedback|
|Evaluation Engineering|How should agent performance be measured?|Evals, benchmarks|
|Agentic Engineering|How can an effective agent system be designed and operated?|Integration of the above disciplines|

These disciplines overlap and do not constitute a universally standardized taxonomy.

### II.vi.A. Key Distinctions

|Concept|Key Responsibility|
|:-----:|:----------------:|
|Model|Intelligence|
|Agent|Goal-directed behavior|
|Harness|Execution and control|
|AGENTS.md|Operational guidance|
|Skill|Procedural knowledge|
|Tool|Executable capability|
|MCP|External connectivity|
|Context|Information available now|
|Memory|Information retained for later|
|Thread|Logical continuity|
|Session|Interaction or execution continuity|
|State|Current system condition|
|Checkpoint|Recoverability|
|Workflow|Execution procedure|
|Evaluation|Quality measurement|

---

### Reference
- OpenAI Codex as a Platform: Build on the Open Agent Harness, https://developers.openai.com/blog/codex-as-a-platform, 2026-12-22-Tue.
- OpenAI Codex Open-Source Repository, https://github.com/openai/codex, 2026-12-22-Tue.
- OpenAI Codex App Server, https://developers.openai.com/codex/app-server, 2026-12-22-Tue.
- OpenAI Agents SDK: Running Agents, https://developers.openai.com/api/docs/guides/agents/running-agents, 2026-12-22-Tue.
- OpenAI Run Long-Horizon Tasks with Codex, https://developers.openai.com/blog/run-long-horizon-tasks-with-codex, 2026-12-22-Tue.
- OpenAI Model Spec, https://model-spec.openai.com/, 2026-12-22-Tue.
- OpenAI Custom Instructions with AGENTS.md, https://developers.openai.com/codex/guides/agents-md, 2026-12-22-Tue.
- AGENTS.md Open Standard, https://agents.md/, 2026-12-22-Tue.
- OpenAI Rethinking Skills and Prompts for GPT-6 Astra, https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra, 2026-12-22-Tue.
- OpenAI Conversation State, https://developers.openai.com/api/docs/guides/conversation-state, 2026-12-22-Tue.
- OpenAI Context Compaction, https://developers.openai.com/api/docs/guides/compaction, 2026-12-22-Tue.
- Anthropic Effective Context Engineering for AI Agents, https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents, 2026-12-22-Tue.
- Anthropic Explore the Context Window, https://code.claude.com/docs/en/context-window, 2026-12-22-Tue.
- OpenAI Memory in ChatGPT, https://help.openai.com/en/articles/8590148-memory-in-chatgpt, 2026-12-22-Tue.
- OpenAI Projects in ChatGPT, https://help.openai.com/en/articles/10169521-projects-in-chatgpt, 2026-12-22-Tue.
- OpenAI Conversation State, https://developers.openai.com/api/docs/guides/conversation-state, 2026-12-22-Tue.
- OpenAI Agents API: Sessions, https://developers.openai.com/api/docs/guides/agents-api/sessions, 2026-12-22-Tue.
- OpenAI Codex App Server: Thread and Turn Management, https://developers.openai.com/codex/app-server, 2026-12-22-Tue.
- Anthropic How Claude Remembers Your Project, https://code.claude.com/docs/en/memory, 2026-12-22-Tue.
- https://developers.openai.com/blog/codex-as-a-platform?site_locale=en, 2026-12-22-Tue.
- Agent Skills Official Website, https://agentskills.io/, 2026-12-22-Tue.
- Agent Skills Format Specification, https://agentskills.io/specification, 2026-12-22-Tue.
- OpenAI Build Skills, https://developers.openai.com/codex/skills, 2026-12-22-Tue.
- OpenAI Public Skills Repository, https://github.com/openai/skills, 2026-12-22-Tue.
- Anthropic Extend Claude with Skills, https://code.claude.com/docs/en/skills, 2026-12-22-Tue.
- Google Gemini CLI Agent Skills, https://geminicli.com/docs/cli/skills/, 2026-12-22-Tue.
- OpenAI Function Calling, https://developers.openai.com/api/docs/guides/function-calling, 2026-12-22-Tue.
- Model Context Protocol Official Website, https://modelcontextprotocol.io/, 2026-12-22-Tue.
- MCP Architecture Overview, https://modelcontextprotocol.io/docs/learn/architecture, 2026-12-22-Tue.
- MCP Specification, https://modelcontextprotocol.io/specification/, 2026-12-22-Tue.
- MCP Open-Source Repository, https://github.com/modelcontextprotocol, 2026-12-22-Tue.
