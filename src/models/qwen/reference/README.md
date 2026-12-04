# Qwen3.8 chat-template reference

The compiled formatter is pinned to `Qwen/Qwen3.8-27B` revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
The official `Qwen/Qwen3.8-Flash-Next` template at revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540` has the same SHA-256.
The two pinned `tokenizer.json` files are also byte-identical.
Both default to `enable_thinking=true`, `reasoning_effort="xhigh"`, and
`preserve_thinking=true`. Native efforts are `low`, `medium`, and `xhigh`;
medium adds no effort instruction. Explicit thinking-off suppresses the
effort instruction and closes the generation prompt's thinking block.

- Official `chat_template.jinja` SHA-256:
  `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`
- Repository copy with its terminating LF SHA-256:
  `514d5304fcac63bda60e6faf860d5657010cf43cbc4c633c8bf678ee184e7a37`
- Official `tokenizer.json` SHA-256:
  `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`
- Recognized Unsloth Qwen3.8 GGUF template SHA-256:
  `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`

`chat_template.jinja` is reference data only. Gufo validates recognized
artifact hashes and executes the bounded C++ implementation.

Full rendered-byte goldens cover tools before system instructions, the Unsloth
artifact's leading developer-message extension, tool-loop reasoning retention,
Unicode trimming around images and optional `Picture N:` numbering.
The reference rejects late system/developer messages; Gufo hoists them into
the leading system turn in their original order. Tool/system cases also compare
complete token sequences using the real GGUF tokenizer.

The tokenizer applies NFC normalization and the pinned Unicode split pattern,
including Unicode case-insensitive contractions, letter/mark runs and
trailing-whitespace backtracking. Ten raw-text
goldens check exact token IDs for spacing, code, accents, scripts with combining
marks, Unicode number categories and special-token boundaries on both models.

# Qwen4 chat-template reference

`qwen4_chat_template.jinja` is the `tokenizer.chat_template` embedded in the
official `Qwen/Qwen4-35B-A3B` GGUF (LF line endings, SHA-256
`fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f`). The
repository's `tokenizer-compat/chat_template.jinja` is the same text with CRLF
line endings (SHA-256
`33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`); both are
pinned. It is reference data only: `chat_template_qwen4.cpp` is compiled from
the official `encoding_qwen4.py`, whose text the unit-test goldens reproduce.

Qwen4 shares the `qwen4exp` architecture with Qwen3.8-Flash-Next. An artifact
is Qwen4 when its `tokenizer.ggml.pre` is `qwen4` or its `general.name`
contains `Qwen4`, and it must then carry a pinned Qwen4 template; any other
`qwen4exp` template is refused instead of getting the Qwen3.8 formatter.
Efforts are `xhigh`, `high` (default), `low` and `off` (disabled thinking);
provider-neutral `minimal`/`medium`/`max` map to `low`/`high`/`xhigh`.
The generation prompt ends with the `<think>` control token (followed by
`</think>` when off); history is `<think>reasoning</think>answer` with no
padding newlines; tool calls and results follow the encoder's syntax. Message
text, reasoning, tool schemas and tool-call bodies are isolated data spans, so
control-token spellings in them tokenize as ordinary text.

`qwen4_unsloth_chat_template.jinja` is the template the Unsloth UD Qwen4 GGUFs
embed (11,373 bytes, SHA-256
`50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`), a third
pinned hash for the same formatter. It differs from the official GGUF template
only in the assistant turn: it writes `'<think>' + reasoning + '</think>' +
content`, where the official one writes `<think>` and then `think_completion`
(`reasoning + '</think>'`, or `'</think>'` alone for effort off with empty
reasoning). Both are always `<think>reasoning</think>content`, so they render
identically.
