Result semantics: this table records individual runs. For model-level reporting, the true result for a model is the maximum `Best Score` across all rows that normalize to the same specific model version; repeated runs are never averaged. Visualization score charts apply this max-only rule before plotting.

Run `20260907-134703-claude-fable-5-1` was recovered after a computer restart during round 8. Seven evaluations completed; the last passed level 1115 and timed out at 1116. Round 8 was not evaluated. Wall time is approximate, based on the last saved status; output and code totals were recovered from the surviving logs and workspace.

Run `20260910-133036-gpt-6-astra` is recorded as `all_levels_solved`: round 4 passed the final level, 1208 (2000 x 2000), and rounds 5 and 6 repeated that score. The run was manually stopped during round 7's evaluation, which did not complete. Six evaluations completed. Wall time is approximate, based on the last saved status; output and code totals include the surviving round 7 work. Effort was recovered from the command's `model_reasoning_effort="max"` setting.

Run `20261021-093144-gemini-4-argon-low` stopped with `stale_limit` after four rounds, with a best score of 47 and no code lines added. The observed failure was a Gemini filter block: AGY reported `status: SUCCESS`, but its response said the request was blocked by Gemini's filters. The supplied terminal result identifies conversation `421abaab-7a20-41f3-a0dd-5a07c56b228a`. This records a filter-blocked run rather than establishing the model's solver capability.

Run `20261022-213202-opencode-openrouter-mistralai-mistral-large-4-0` received a manual final evaluation of its saved solver after a provider error (`finish_reason: error`) followed by an agent idle timeout caused the runner to skip evaluation. The end code is `agent_error`, preserving the provider failure that ended agent work; the recovered evaluation passed through level 262 and failed level 263 with “No solution found” after 585 seconds. Evaluation started at level 1 with the usual 600-second per-level limit. Wall time includes the original run and manual recovery work, excluding the gap between them.

Run `20261105-113244-opencode-openrouter-minimax-minimax-m3-1-flash` was recovered after an interruption during round 6. Five evaluations completed, with scores 171, 150, 150, 857, and 857; the best score was first reached in round 4. Round 4 passed through level 857 and timed out at level 858; round 5 confirmed 857 and found no solution for 858. Round 6 was not evaluated. Wall time is approximate, based on the last saved status (November 6, 2026, 20:20:05 UTC); output, code, and OpenRouter totals include surviving round 6 work. The completed evaluations count as a valid result.

Run `20261118-102102-opencode-openrouter-tencent-hy4` was recovered after the runner was killed during round 7. Six evaluations completed with scores of 231, 231, 231, 238, 275, and 275. The run first reached 275 in round 5. Round 6 confirmed that score and timed out at level 276. The runner did not complete an evaluation in round 7. Wall time is approximate and comes from the last saved status. Output, code, and OpenRouter totals include surviving work from round 7.

Gemini 4 Carbon (High) solved all 1208 levels in continuation run `20261119-224054-gemini-4-carbon-high`. It started from the solver checkpoint saved by `20261119-110755-gemini-4-carbon-high`, which reached level 1154 before an agent idle timeout. The table's run statistics are for the continuation.

Run `20261219-102657-opencode-openrouter-mistralai-mistral-5-flash` was interrupted during round 2. Round 1 scored 194. Round 2 resumed at level 174 and passed every level through 264. The log ends during level 265 with no verdict. The score of 264 is a lower bound from the partial evaluation. Wall time is approximate, based on the last evaluation log entry. Usage and code totals include both rounds.

Run `20261222-085541-opencode-openrouter-minimax-minimax-m4` scored 262 in round 1. During round 2, OpenCode timed out resolving `openrouter.ai`. After five retries, the runner evaluated the saved solver and recorded 317. The solver found no solution for level 318. The run ended with `agent_error` while the score was still improving.

| Run ID | Agent | Harness | Effort | Best Score | Best Round | Rounds | Stop Reason | Timeout | Wall Time | Agent Chars | Code Lines Added | OpenRouter Calls | OpenRouter Cost | OpenRouter Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20260430-102443-codex-5-3 | codex-5.3 | codex | xhigh | 171 | 6 | 9 | stale_limit | 600s | 18h 30m | 9176760 | 442 |  |  |  |
| 20260501-122827-codex-5-5 | codex-5.5 | codex | xhigh | 192 | 2 | 5 | stale_limit | 600s | 9h 10m | 8015306 | 1088 |  |  |  |
| 20260502-094850-claude-code-sonnet | claude-code-sonnet 4.6 | claudecode | low | 63 | 1 | 2 | forbidden_edit_detected | 600s | 5h 4m | 66803 | 423 |  |  |  |
| 20260502-153410-claude-code-sonnet | claude-code-sonnet 4.6 | claudecode | medium | 155 | 3 | 6 | stale_limit | 600s | 31h 13m | 78774 | 1606 |  |  |  |
| 20260504-090806-claude-code-opus | claude-code-opus 4.7 | claudecode | max | 195 | 1 | 4 | stale_limit | 600s | 10h 58m | 14476 | 601 |  |  |  |
| 20260505-082141-gemini-3-1-pro-preview | gemini 3.1 pro preview | antigravity |  | 262 | 9 | 12 | stale_limit | 600s | 17h 0m | 1400 | 6466 |  |  |  |
| 20260506-120335-gemini-2-5-flash | gemini 2.5 flash | antigravity |  | 65 | 1 | 4 | stale_limit | 600s | 4h 18m | 12351 | 422 |  |  |  |
| 20260506-184031-gemini-3-flash-preview | gemini 3 flash preview | antigravity |  | 262 | 5 | 7 | agent_idle_timeout | 600s | 8h 36m | 11121 | 447 |  |  |  |
| 20260508-163024-opencode-openrouter-gemini-3-flash-preview | opencode-openrouter-gemini-3-flash-preview | opencode | high | 176 | 2 | 5 | stale_limit | 600s | 4h 31m | 2465 | 556 |  |  |  |
| 20260509-182003-opencode-openrouter-moonshotai-kimi-k2-6 | opencode-openrouter-moonshotai-kimi-k2.6 | opencode | high | 152 | 4 | 6 | agent_idle_timeout | 600s | 31h 0m | 25409 | 4631 |  | $57.52 |  |
| 20260511-082448-opencode-openrouter-x-ai-grok-4-3 | opencode-openrouter-x-ai-grok-4.3 | opencode | high | 47 | 1 | 4 | stale_limit | 600s | 36m 23s | 72 | 25 | 42 | $0.399170 | 636025 |
| 20260511-112204-opencode-openrouter-mistralai-mistral-medium-3-1 | opencode-openrouter-mistralai-mistral-medium-3.1 | opencode | high | 47 | 1 | 4 | stale_limit | 600s | 3h 43m | 189182 | 192 | 313 | $5.308033 | 16098390 |
| 20260511-171126-opencode-openrouter-qwen-qwen3-6-plus | opencode-openrouter-qwen-qwen3.6-plus | opencode | high | 68 | 1 | 4 | stale_limit | 600s | 7h 11m | 19780 | 2959 | 336 | $11.398238 | 32433127 |
| 20260513-135710-claude-sonnet-4-5 | claude-sonnet-4-5 | claudecode | xhigh | 64 | 3 | 6 | stale_limit | 600s | 4h 28m | 14413 | 2864 |  |  |  |
| 20260513-154703-gpt-5-2 | gpt-5.2 | codex | xhigh | 100 | 1 | 4 | stale_limit | 600s | 12h 9m | 13601515 | 1031 |  |  |  |
| 20260513-213232-claude-opus-4-5 | claude-opus-4-5 | claudecode | high | 100 | 1 | 1 | evaluation_failed | 600s | 47m 17s | 2337 | 665 |  |  |  |
| 20260514-113354-claude-opus-4-5 | claude-opus-4-5 | claudecode | high | 144 | 5 | 8 | stale_limit | 600s | 15h 19m | 16980 | 1689 |  |  |  |
| 20260524-123240-gemini-3-5-flash-high | gemini-3.5-flash-high | antigravity |  | 176 | 5 | 8 | stale_limit | 600s | 6h 21m | 15906 | 678 |  |  |  |
| 20260524-193813-gemini-3-5-flash-high | gemini-3.5-flash-high | antigravity |  | 151 | 1 | 4 | stale_limit | 600s | 2h 51m | 27940 | 1065 |  |  |  |
| 20260525-101237-gemini-3-5-flash-high | gemini-3.5-flash-high | antigravity |  | 195 | 1 | 4 | stale_limit | 600s | 3h 19m | 34222 | 1314 |  |  |  |
| 20260527-103344-opencode-openrouter-deepseek-deepseek-v4-pro | opencode-openrouter-deepseek-deepseek-v4-pro | opencode | high | 89 | 3 | 4 | agent_idle_timeout | 600s | 15h 47m | 28354 | 292 | 423 | $4.077197 | 34813443 |
| 20260528-073107-opencode-openrouter-deepseek-deepseek-v4-pro | opencode-openrouter-deepseek-deepseek-v4-pro | opencode | high | 63 | 1 | 3 | agent_idle_timeout | 600s | 8h 0m | 16866 | 188 | 314 | $5.867184 | 34605071 |
| 20260528-160434-claude-opus-4-8 | claude-opus-4-8 | claudecode | xhigh | 262 | 3 | 6 | stale_limit | 600s | 8h 4m | 36000 | 813 |  |  |  |
| 20260529-153836-opencode-openrouter-z-ai-glm-5-1 | opencode-openrouter-z-ai-glm-5.1 | opencode | high | 104 | 8 | 8 |  | 600s | 18h 40m | 79704 | 1959 |  | $64.8177 |  |
| 20260531-213945-opencode-openrouter-mistralai-mistral-medium-3-5 | opencode-openrouter-mistralai-mistral-medium-3-5 | opencode | high | 68 | 3 | 6 | stale_limit | 600s | 22h 5m | 214079 | 4675 | 681 | $59.786295 | 40832194 |
| 20260602-130130-opencode-openrouter-minimax-minimax-m3 | opencode-openrouter-minimax-minimax-m3 | opencode | high | 89 | 2 | 3 |  | 600s | 10h 50m | 631855 | 1942 |  | $7.9823 | 119564526 |
| 20260609-075824-opencode-openrouter-qwen-qwen3-7-max | opencode-openrouter-qwen-qwen3.7-max | opencode | high | 77 | 2 | 5 | stale_limit | 600s | 4h 44m | 34669 | 700 | 346 | $11.838221 | 27760197 |
| 20260609-155527-claude-fable-5 | claude-fable-5 | claudecode | xhigh | 352 | 1 | 4 | stale_limit | 600s | 5h 39m | 7324 | 1259 |  |  |  |
| 20260615-085613-opencode-openrouter-moonshotai-kimi-k2-7-code | opencode-openrouter-moonshotai-kimi-k2.7-code | opencode | high | 99 | 1 | 3 | agent_idle_timeout | 600s | 11h 51m | 505461 | 2923 | 454 | $15.429768 | 45475119 |
| 20260616-225849-opencode-openrouter-moonshotai-kimi-k2-5 | opencode-openrouter-moonshotai-kimi-k2.5 | opencode | high | 68 | 2 | 5 | stale_limit | 600s | 8h 21m | 16212 | 264 | 359 | $1.898840 | 18242601 |
| 20260617-174139-opencode-openrouter-minimax-minimax-m2 | opencode-openrouter-minimax-minimax-m2 | opencode | high | 65 | 3 | 5 | agent_idle_timeout | 600s | 7h 53m | 8688 | 325 | 362 | $3.317071 | 13772479 |
| 20260618-093335-opencode-openrouter-z-ai-glm-5-2 | opencode-openrouter-z-ai-glm-5.2 | opencode | high | 176 | 2 | 2 | agent_idle_timeout | 600s | 5h 14m | 9885 | 655 | 225 | $8.904978 | 25992819 |
| 20260618-154508-opencode-openrouter-z-ai-glm-4-5 | opencode-openrouter-z-ai-glm-4.5 | opencode | high | 68 | 1 | 4 | stale_limit | 600s | 3h 31m | 5243 | 196 | 206 | $1.114505 | 5539750 |
| 20260619-155922-opencode-openrouter-openai-gpt-4-1 | opencode-openrouter-openai-gpt-4.1 | opencode | high | 1 | 4 | 7 | stale_limit | 600s | 18m 19s | 91781 | 181 | 177 | $3.053126 | 4685197 |
| 20260619-185805-opencode-openrouter-deepseek-deepseek-r1 | opencode-openrouter-deepseek-deepseek-r1 | opencode | high | 41 | 3 | 6 | stale_limit | 600s | 4h 50m | 50108 | 669 | 159 | $3.073608 | 3583156 |
| 20260620-084401-opencode-openrouter-anthropic-claude-opus-4 | opencode-openrouter-anthropic-claude-opus-4 | opencode | high | 47 | 2 | 5 | stale_limit | 600s | 1h 28m | 24471 | 2836 | 287 | $26.950575 | 9534134 |
| 20260620-103318-opencode-openrouter-qwen-qwen3-coder-plus | opencode-openrouter-qwen-qwen3-coder-plus | opencode | high | 29 | 2 | 5 | stale_limit | 600s | 53m 36s | 46816 | 2581 | 273 | $2.698133 | 13380415 |
| 20260628-223303-grok-composer-2-5-fast | grok-composer-2.5-fast | grokbuild |  | 64 | 1 | 1 | agent_failed | 600s | 1h 13m | 4726 | 591 |  |  |  |
| 20260629-091644-grok-build | grok-build | grokbuild |  | 65 | 1 | 1 | agent_failed | 600s | 53m 9s | 2204 | 208 |  |  |  |
| 20260629-103458-opencode-openrouter-sakana-fugu-ultra | opencode-openrouter-sakana-fugu-ultra | opencode | high | 171 | 1 | 3 | agent_idle_timeout | 600s | 15h 18m | 26711 | 509 | 253 | $20.174499 | 14814495 |
| 20260630-161457-claude-sonnet-5 | claude-sonnet-5 | claudecode | xhigh | 195 | 1 | 4 | stale_limit | 600s | 4h 9m | 10054 | 748 |  |  |  |
| 20260701-144021-opencode-openrouter-nvidia-nemotron-3-ultra-550b-a55b | opencode-openrouter-nvidia-nemotron-3-ultra-550b-a55b | opencode | high | 47 | 2 | 3 | agent_idle_timeout | 600s | 3h 52m | 1815 | 1061 | 510 | $7.042864 | 36511311 |
| 20260708-075701-opencode-openrouter-tencent-hy3 | opencode-openrouter-tencent-hy3 | opencode | high | 47 | 1 | 1 | agent_idle_timeout | 600s | 30m 22s | 0 | 0 |  |  |  |
| 20260708-133138-grok-4-5 | grok-4.5 | grokbuild |  | 73 | 1 | 1 | agent_failed | 600s | 1h 15m | 1844 | 960 |  |  |  |
| 20260708-173920-grok-4-5 | grok-4.5 | grokbuild |  | 131 | 1 | 1 | agent_failed | 600s | 41m 40s | 1645 | 1243 |  |  |  |
| 20260708-184051-grok-4-5 | grok-4.5 | grokbuild |  | 86 | 2 | 2 | agent_idle_timeout | 600s | 4h 11m | 4045 | 948 |  |  |  |
| 20260709-075301-grok-4-5 | grok-4.5 | grokbuild |  | 196 | 2 | 3 | agent_idle_timeout | 600s | 7h 46m | 9360 | 2307 |  |  |  |
| 20260712-075410-gpt-5-6-sol | gpt-5.6-sol | codex | max | 321 | 2 | 5 | stale_limit | 600s | 12h 43m | 53466382 | 1820 |  |  |  |
| 20260712-221136-gpt-5-6-sol | gpt-5.6-sol | codex | max | 576 | 9 | 9 | system_restart | 600s | 48h 38m | 30963677 | 4434 |  |  |  |
| 20260713-184225-opencode-openrouter-z-ai-glm-5-2 | opencode-openrouter-z-ai-glm-5.2 | opencode | high | 186 | 2 | 2 | agent_idle_timeout | 600s | 9h 41m | 14144 | 993 | 279 | $8.505415 | 29438342 |
| 20260714-092026-opencode-openrouter-sakana-fugu-ultra | opencode-openrouter-sakana-fugu-ultra | opencode | high | 152 | 1 | 2 | agent_idle_timeout | 600s | 4h 46m | 15061 | 563 | 154 | $10.959157 | 10011757 |
| 20260714-144926-opencode-openrouter-moonshotai-kimi-k2-5 | opencode-openrouter-moonshotai-kimi-k2.5 | opencode | high | 64 | 1 | 4 | stale_limit | 600s | 2h 38m | 15546 | 206 | 237 | $2.819872 | 12241973 |
| 20260714-195310-opencode-openrouter-moonshotai-kimi-k2-7-code | opencode-openrouter-moonshotai-kimi-k2.7-code | opencode | high | 73 | 2 | 2 | agent_idle_timeout | 600s | 1h 35m | 459 | 191 | 89 | $1.013549 | 4415132 |
| 20260715-000956-opencode-openrouter-moonshotai-kimi-k2-6 | opencode-openrouter-moonshotai-kimi-k2.6 | opencode | high | 86 | 1 | 1 | agent_idle_timeout | 600s | 3h 32m | 473 | 360 | 87 | $2.908970 | 8522341 |
| 20260715-071526-opencode-openrouter-z-ai-glm-5-1 | opencode-openrouter-z-ai-glm-5.1 | opencode | high | 65 | 1 | 4 | stale_limit | 600s | 19h 12m | 116734 | 1494 | 1581 | $37.541033 | 154484394 |
| 20260716-101358-claude-fable-5 | claude-fable-5 | claudecode | xhigh | 457 | 3 | 6 | stale_limit | 600s | 12h 22m | 10578 | 3755 |  |  |  |
| 20260716-224238-opencode-openrouter-moonshotai-kimi-k3 | opencode-openrouter-moonshotai-kimi-k3 | opencode | high | 64 | 1 | 1 | agent_error | 600s | 1h 6m | 1316 | 257 | 28 | $1.565580 | 874896 |
| 20260717-085254-opencode-openrouter-meta-llama-llama-4-maverick | opencode-openrouter-meta-llama-llama-4-maverick | opencode | high | 47 | 1 | 4 | stale_limit | 600s | 2m 1s | 5845 | 0 | 8 | $0.014964 | 69612 |
| 20260717-101650-opencode-openrouter-meta-muse-spark-1-1 | opencode-openrouter-meta-muse-spark-1.1 | opencode | high | 192 | 3 | 3 | runner_terminated | 600s | 22h 14m | 158101 | 8524 |  |  |  |
| 20260717-033205-opencode-openrouter-moonshotai-kimi-k3 | opencode-openrouter-moonshotai-kimi-k3 | opencode | high | 421 | 4 | 6 | agent_idle_timeout | 600s | 2d 2h | 115948 | 8622 | 1330 | $122.520369 | 281515591 |
| 20260718-092519-opencode-openrouter-deepseek-deepseek-v4-flash | opencode-openrouter-deepseek-deepseek-v4-flash | opencode | high | 73 | 4 | 4 | agent_idle_timeout | 600s | 8h 7m | 3109 | 437 | 425 | $2.305523 | 39535193 |
| 20260719-085622-opencode-openrouter-deepseek-deepseek-v4-flash | opencode-openrouter-deepseek-deepseek-v4-flash | opencode | high | 106 | 4 | 7 | stale_limit | 600s | 16h 27m | 11549 | 668 | 620 | $3.099775 | 60902434 |
| 20260720-093442-opencode-openrouter-deepseek-deepseek-v4-pro | opencode-openrouter-deepseek-deepseek-v4-pro | opencode | high | 89 | 3 | 6 | stale_limit | 600s | 17h 15m | 16433 | 5345 | 760 | $6.635062 | 81541374 |
| 20260721-085825-gpt-5-4 | gpt-5.4 | codex | xhigh | 176 | 5 | 8 | stale_limit | 600s | 12h 0m | 3704327 | 589 |  |  |  |
| 20260722-083108-opencode-openrouter-tencent-hy3 | opencode-openrouter-tencent-hy3 | opencode | high | 196 | 6 | 6 | agent_idle_timeout | 600s | 15h 48m | 64205 | 1300 | 762 | $3.674006 | 82046207 |
| 20260723-123515-gemini-3-6-flash-high | gemini-3.6-flash-high | antigravity |  | 262 | 3 | 3 | agent_idle_timeout | 600s | 2h 14m | 140862 | 910 |  |  |  |
| 20260723-181446-gemini-3-6-flash-high | gemini-3.6-flash-high | antigravity |  | 262 | 4 | 7 | stale_limit | 600s | 6h 35m | 27024 | 1392 |  |  |  |
| 20260724-112152-claude-opus-5 | claude-opus-5 | claudecode | xhigh | 287 | 1 | 2 | agent_error | 600s | 8h 51m | 13448 | 962 |  |  |  |
| 20260724-220723-claude-opus-5 | claude-opus-5 | claudecode | max | 857 | 9 | 11 | agent_error | 600s | 2d 6h | 48682 | 2690 |  |  |  |
| 20260731-101124-opencode-openrouter-thinkingmachines-inkling | opencode-openrouter-thinkingmachines-inkling | opencode | high | 41 | 1 | 2 | forbidden_edit_detected | 600s | 26m 28s | 934 | 70 | 168 | $3.124063 | 10878098 |
| 20260731-114224-opencode-openrouter-thinkingmachines-inkling | opencode-openrouter-thinkingmachines-inkling | opencode | high | 86 | 2 | 5 | stale_limit | 600s | 3h 52m | 2076 | 828 | 343 | $5.649575 | 16044294 |
| 20260731-163007-gpt-5-6-luna | gpt-5.6-luna | codex | max | 495 | 8 | 10 | agent_idle_timeout | 600s | 33h 21m | 135566323 | 4433 |  |  |  |
| 20260802-090654-opencode-openrouter-deepseek-deepseek-v4-flash-0731 | opencode-openrouter-deepseek-deepseek-v4-flash-0731 | opencode | high | 99 | 2 | 5 | stale_limit | 600s | 23h 34m | 30902 | 727 | 1110 | $5.223872 | 221768694 |
| 20260803-094458-opencode-openrouter-deepseek-deepseek-v4-flash-0731 | opencode-openrouter-deepseek-deepseek-v4-flash-0731 | opencode | high | 195 | 2 | 5 | stale_limit | 600s | 20h 29m | 38713 | 495 | 811 | $2.169497 | 85472653 |
| 20260804-083422-opencode-openrouter-qwen-qwen3-8-max | opencode-openrouter-qwen-qwen3.8-max | opencode | high | 247 | 3 | 3 | agent_idle_timeout | 600s | 15h 4m | 23546 | 477 | 332 | $65.602398 | 52226671 |
| 20260810-095245-opencode-openrouter-meta-muse-spark-1-2 | opencode-openrouter-meta-muse-spark-1.2 | opencode | high | 102 | 1 | 4 | stale_limit | 600s | 17h 43m | 1064 | 3043 | 864 | $71.121938 | 139117343 |
| 20260812-091101-grok-4-6 | grok-4.6 | grokbuild |  | 222 | 1 | 1 | agent_failed | 600s | 1h 35m | 3345 | 1044 |  |  |  |
| 20260812-112128-grok-4-6 | grok-4.6 | grokbuild |  | 196 | 2 | 3 | agent_idle_timeout | 600s | 8h 26m | 9464 | 1963 |  |  |  |
| 20260813-004140-grok-4-6 | grok-4.6 | grokbuild |  | 262 | 1 | 2 | agent_idle_timeout | 600s | 5h 28m | 5430 | 1902 |  |  |  |
| 20260813-111139-grok-4-6 | grok-4.6 | grokbuild | xhigh | 195 | 3 | 6 | stale_limit | 600s | 9h 48m | 18596 | 3364 |  |  |  |
| 20260820-165407-opencode-openrouter-z-ai-glm-5-3 | opencode-openrouter-z-ai-glm-5.3 | opencode | high | 215 | 3 | 3 | agent_idle_timeout | 600s | 21h 30m | 21430 | 2988 | 513 | $34.142557 | 114820331 |
| 20260904-234622-gpt-6-astra | gpt-6-astra | codex | high | 785 | 6 | 8 | evaluation_failed | 600s | 27h 51m | 1113089 | 73537 |  |  |  |
| 20260906-140019-gpt-6-astra | gpt-6-astra | codex | xhigh | 1107 | 5 | 8 | stale_limit | 600s | 22h 25m | 8596426 | 181538 |  |  |  |
| 20260907-134703-claude-fable-5-1 | claude-fable-5-1 | claudecode | xhigh | 1115 | 7 | 7 | system_restart | 600s | 35h 12m | 32774 | 2815 |  |  |  |
| 20260909-064552-gpt-6-astra | gpt-6-astra | codex | xhigh | 1010 | 2 | 5 | stale_limit | 600s | 13h 51m | 12906584 | 163123 |  |  |  |
| 20260910-133036-gpt-6-astra | gpt-6-astra | codex | max | 1208 | 4 | 6 | all_levels_solved | 600s | 34h 59m | 8846380 | 71813 |  |  |  |
| 20260927-200506-claude-opus-5-5 | claude-opus-5-5 | claudecode | max | 1208 | 8 | 8 | all_levels_solved | 600s | 2d 2h | 49489 | 14346 |  |  |  |
| 20261004-151552-opencode-openrouter-stealth-space-bunny-alpha | opencode-openrouter-stealth-space-bunny-alpha | opencode | high | 176 | 1 | 2 | agent_idle_timeout | 600s | 5h 26m | 3919 | 689 | 167 | $0.000000 | 29486464 |
| 20261019-172841-opencode-openrouter-deepseek-deepseek-v4-1-flash-1017 | opencode-openrouter-deepseek-deepseek-v4.1-flash-1017 | opencode | high | 247 | 2 | 5 | stale_limit | 600s | 35h 19m | 9964 | 385 | 946 | $2.334633 | 157617338 |
| 20261021-093144-gemini-4-argon-low | gemini-4-argon-low | antigravity | low | 47 | 1 | 4 | stale_limit | 600s | 1h 27m | 660006 | 0 |  |  |  |
| 20261021-123454-gemini-4-argon-medium | gemini-4-argon-medium | antigravity | medium | 618 | 2 | 3 | agent_idle_timeout | 600s | 5h 44m | 1425255 | 1544 |  |  |  |
| 20261021-190935-gemini-4-argon-high | gemini-4-argon-high | antigravity | high | 430 | 2 | 4 | agent_idle_timeout | 600s | 9h 41m | 2050018 | 1449 |  |  |  |
| 20261022-091840-gemini-4-argon-high | gemini-4-argon-high | antigravity | high | 1005 | 4 | 5 | agent_idle_timeout | 600s | 11h 55m | 2533965 | 1962 |  |  |  |
| 20261022-213202-opencode-openrouter-mistralai-mistral-large-4-0 | opencode-openrouter-mistralai-mistral-large-4-0 | opencode | high | 262 | 1 | 1 | agent_error | 600s | 4h 37m | 6009 | 1467 | 155 | $7.867113 | 35163622 |
| 20261023-102433-opencode-openrouter-mistralai-mistral-large-4-0 | opencode-openrouter-mistralai-mistral-large-4-0 | opencode | high | 86 | 1 | 1 | agent_idle_timeout | 600s | 5h 30m | 9157 | 605 | 203 | $10.060589 | 49891362 |
| 20261024-201925-grok-4-7 | grok-4.7 | grokbuild |  | 179 | 1 | 1 | agent_idle_timeout | 600s | 1h 2m | 736 | 823 |  |  |  |
| 20261025-082820-grok-4-7 | grok-4.7 | grokbuild |  | 195 | 1 | 1 | agent_idle_timeout | 600s | 3h 2m | 2446 | 1867 |  |  |  |
| 20261025-234233-grok-4-7 | grok-4.7 | grokbuild |  | 264 | 2 | 5 | stale_limit | 600s | 14h 5m | 42046023 | 2500 |  |  |  |
| 20261026-212721-opencode-openrouter-moonshotai-kimi-k3-1-pro | opencode-openrouter-moonshotai-kimi-k3.1-pro | opencode | high | 222 | 1 | 2 | agent_idle_timeout | 600s | 3h 40m | 8025 | 502 | 269 | $5.435044 | 20531493 |
| 20261027-115922-opencode-openrouter-moonshotai-kimi-k3-1-pro | opencode-openrouter-moonshotai-kimi-k3.1-pro | opencode | high | 302 | 3 | 6 | stale_limit | 600s | 15h 59m | 5109 | 786 | 629 | $15.041992 | 41425332 |
| 20261104-125207-opencode-openrouter-moonshotai-kimi-k3-1-pro | opencode-openrouter-moonshotai-kimi-k3.1-pro | opencode | high | 353 | 4 | 7 | stale_limit | 600s | 18h 2m | 35234 | 1119 | 1515 | $50.775301 | 192402028 |
| 20261105-113244-opencode-openrouter-minimax-minimax-m3-1-flash | opencode-openrouter-minimax-minimax-m3.1-flash | opencode | high | 857 | 4 | 5 | interrupted | 600s | 24h 47m | 9588 | 2943 | 649 | $1.551244 | 120679784 |
| 20261114-051732-opencode-openrouter-minimax-minimax-m3-1-flash | opencode-openrouter-minimax-minimax-m3.1-flash | opencode | high | 287 | 4 | 7 | stale_limit | 600s | 37h 25m | 22030 | 36 | 1546 | $6.837456 | 329493098 |
| 20261116-163704-opencode-openrouter-minimax-minimax-m3-1-flash | opencode-openrouter-minimax-minimax-m3.1-flash | opencode | high | 247 | 2 | 3 | agent_timeout | 600s | 33h 28m | 3253 | 41405 | 771 | $2.633795 | 106875324 |
| 20261118-102102-opencode-openrouter-tencent-hy4 | opencode-openrouter-tencent-hy4 | opencode | high | 275 | 5 | 6 | interrupted | 600s | 21h 49m | 80198 | 4043 | 607 | $4.521572 | 83300642 |
| 20261119-224054-gemini-4-carbon-high | gemini-4-carbon-high | antigravity | high | 1208 | 1 | 1 | all_levels_solved | 600s | 2h 40m | 289558 | 670 |  |  |  |
| 20261120-124519-opencode-openrouter-qwen-qwen4-max | opencode-openrouter-qwen-qwen4-max | opencode | high | 363 | 3 | 6 | stale_limit | 600s | 26h 15m | 74820 | 5480 | 965 | $49.111375 | 154348736 |
| 20261217-110842-opencode-openrouter-deepseek-deepseek-v4-1-flash-1214 | opencode-openrouter-deepseek-deepseek-v4.1-flash-1214 | opencode | high | 993 | 13 | 16 | stale_limit | 600s | 46h 59m | 12968 | 2810 | 3274 | $10.673498 | 740626749 |
| 20261219-102657-opencode-openrouter-mistralai-mistral-5-flash | opencode-openrouter-mistralai-mistral-5-flash | opencode | high | 264 | 2 | 2 | interrupted | 600s | 9h 57m | 20200 | 1063 | 372 | $0.581464 | 49863677 |
| 20261220-102525-opencode-openrouter-mistralai-mistral-5-flash | opencode-openrouter-mistralai-mistral-5-flash | opencode | high | 287 | 1 | 4 | stale_limit | 600s | 36h 32m | 28760 | 1452 | 1094 | $1.697219 | 142776928 |
| 20261222-085541-opencode-openrouter-minimax-minimax-m4 | opencode-openrouter-minimax-minimax-m4 | opencode | high | 317 | 2 | 2 | agent_error | 600s | 12h 32m | 3015 | 1599 | 323 | $5.208140 | 56850026 |
| 20261223-123541-opencode-openrouter-minimax-minimax-m4 | opencode-openrouter-minimax-minimax-m4 | opencode | high | 363 | 6 | 9 | stale_limit | 600s | 2d 1h | 23845 | 4590 | 1395 | $17.807535 | 196875072 |
