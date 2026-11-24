# Agent file context: primary-source notes

There is no single standard file-viewing policy for repository agents. The common pattern is to expose a compact way to locate relevant files, then let the agent inspect the selected source with a visible boundary:

- [SWE-agent](https://swe-agent.com/0.7/background/aci/) uses a file viewer that presents up to 100 lines at a time, with explicit scrolling and search. It also returns concise file-level search matches. This is bounded navigation, not silent truncation of a requested file.
- [Agentless](https://arxiv.org/abs/2407.01489) first presents a repository tree, asks the model to select likely files, then uses file skeletons to narrow locations before giving the model the complete content of those selected locations. Its approach separates finding a file from reading it.
- [Aider](https://aider.chat/docs/repomap.html) sends a token-budgeted repository map and allows the model to request specific full files when more detail is needed. The map is a locator, not a replacement for file contents.
- [RepoCoder](https://aclanthology.org/2023.emnlp-main.151/) iterates between retrieval and generation, illustrating that a first retrieval can be refined when its query lacked the right terms. It is a code-completion method, not a deployment procedure.

For HerAgent, these are analogies rather than evidence that one code-agent design will transfer unchanged to deployment. A minimal experiment would let the model select command-bearing documentation, scripts, and IaC files from the tree; return each selected, reasonably sized text file in full; and signal explicitly when a file is too large. Keep bounded tails for runtime logs, where recent output is usually the relevant part. Never silently substitute the end of a source file for its whole content.

## Preflight token measurement

[OpenAI's input-token counting endpoint](https://developers.openai.com/api/docs/guides/token-counting) can count the exact proposed Responses request before generation, including message-format and tool/schema tokens. The current Python SDK exposes `client.responses.input_tokens.count(...)`. Local [`tiktoken`](https://github.com/openai/tiktoken) counts plain text cheaply but does not measure the full request, so it is a first estimate rather than a final fit check. The [GPT-5.6 Terra model page](https://developers.openai.com/api/docs/models/gpt-5.6-terra) currently lists a 1,050,000-token context window. Its size does not imply that repeatedly sending large files is economical.

To decide whether to include a file, construct the actual next payload with the candidate file, count it, then require `input_tokens + reserved_output_tokens + safety_margin <= model_context_window`. Also enforce a smaller *cost budget* for the source evidence in each request. If the file exceeds that budget, return its size and line count and let the agent request an explicit range. Count again before the final request. This is a design recommendation inferred from the cited interfaces and counting API, not a claim that those systems use this exact formula.
