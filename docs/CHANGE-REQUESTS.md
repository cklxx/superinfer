# Change requests

D-CR1 — `GenerateChunk.usage` / `TokenDelta.cached_tokens`: the frozen native SSE contract sends
usage only on the terminal chunk, while the Engine seam requires `cached_tokens` on the first delta.
A streaming router cannot translate a nonzero cache hit accurately without buffering the whole
response and losing incremental delivery. Proposal: permit native usage on the first chunk as well
as the terminal chunk; affected owners/consumers A, D, B and F must sign off before any seam change.
No frozen files changed here: D supports zero-cache streaming, accepts early metadata if supplied,
and raises a clear RuntimeError when nonzero cache usage first arrives after the first delta rather
than silently report zero.

F-CR1 — `KVLayout` lacks pool strides and a separate state pointer, and `KVTransferBackend` has no
read channel for `KVExport` metadata; C/F consumers need an approved layout/metadata extension for
heterogeneous device pools. D-1 workaround: one packed host arena (all blocks, then all state
slots), with role adapters encoding first-token/continuation metadata in the transferred opaque
payload. Frozen signatures are unchanged.
