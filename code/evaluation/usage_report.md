# Token Usage and Cost Report

This report covers the final full-dataset run that produced `output.csv`.

| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Total Cost (USD) | Estimated Cost / Request (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local-deterministic-engine | none (stdlib Python agent) | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.0000 |
| **Total** | **500 scored requests** | **0** | **0** | **0** | **0** | **0.00** | **$0.0000** | **$0.0000** |

## Notes

- All retrieval, metric calculation, guardrail verification, constraint parsing, A/B arm aggregation, video segment analysis, and allocation optimization run locally and deterministically in Python with zero external LLM API calls.
- No API keys, credentials, or external model endpoints are required to reproduce `output.csv`.
