# Search pattern in loadtest mode

Valid `load_test` calls only (errors did not consume budget). One-knob share = consecutive call pairs differing in exactly one of the 7 knobs, pooled over pairs. Submitted-config shares are over samples with a valid submitted config.

| model | samples | mean calls | pairs | one-knob share | submitted was tested | submitted never tested |
|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | 72 | 5.7500 | 342 | 37% | 99% | 1% |
| anthropic/claude-opus-5-5 | 72 | 4.7778 | 272 | 28% | 100% | 0% |
| anthropic/claude-sonnet-5-5 (post-freeze) | 72 | 5.9583 | 357 | 27% | 99% | 1% |
| openai-api/cbgptoss/gpt-oss-20b | 72 | 6.6250 | 405 | 46% | 85% | 15% |
| openai-api/cbqwen/qwen3-30b-a3b | 72 | 7.4444 | 465 | 52% | 88% | 12% |
| POOLED | 360 | 6.1111 | 1841 | 40% | 94% | 6% |
