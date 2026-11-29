# Windows C11 streaming recipes

## 64-bit file reads for large GGUF tensors

Use `_fseeki64` on Windows and `fseeko` elsewhere in every helper that seeks by tensor offset. A 32-bit `fseek` truncates positions past 2 GB; the resulting reads return plausible bytes and the failure appears later as NaN logits.

```c
static int fseek_u64(FILE *f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (__int64)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}
```

File position is always `data_blob_offset + tensor.data_offset`. Do not assume the first tensor starts at the blob base.

## Env-gated probes

Gates key on presence. To disable a probe, unset it (`env -u NAME` in shell); assigning `NAME=0` still enables it. Make every expensive diagnostic opt-in and keep a fast prompt-only early-exit mode.

## Spawning the inference child from a server

`popen` on MinGW routes through `cmd.exe`. Two consequences:

- `VAR=value command` prefixes are not shell syntax there. Set engine variables in the parent with `_putenv("NAME=value")` before `popen` so the child inherits them.
- A quoted executable followed by quoted arguments is misparsed. Convert the executable path with `GetShortPathNameA` and pass it unquoted when it contains no spaces; quote only the remaining arguments. Include `<winsock2.h>` before `<windows.h>` and `<io.h>` for `_get_osfhandle`.

Use an in-process loopback self-test: create a connected TCP pair on 127.0.0.1 (or a `socketpair` elsewhere), call the real SSE writer, read the whole response, and assert headers, chunk shape, terminal stop chunk, `[DONE]`, and at least one content chunk. A second mode with `SSE_REAL=1` points the same test at the actual inference binary. Reject a result that contains an inference-failure sentinel.

## SSE transport details

- Emit `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `Connection: keep-alive` before the first chunk.
- Have the CLI print a stream-start marker to stdout once generation begins; the server ignores everything before it. Send loader/banner text to stderr.
- Print one token per line and flush every token. The server strips the line ending before JSON encoding.
- Buffer trailing incomplete UTF-8 bytes across chunks; emit only the longest prefix ending on a complete codepoint. Flush any remainder at end of stream.
- Wait on the child pipe handle with a 30-second timeout; on timeout send `: \n\n` and continue waiting. Break on EOF or error.
- Finish with a chunk carrying `finish_reason` and usage fields, then `data: [DONE]\n\n`.

## Verification order

1. Sandbox self-test proves protocol framing.
2. Real-binary self-test proves child spawning, marker gating, and token chunks.
3. Confirm no inference processes remain after the tests.
