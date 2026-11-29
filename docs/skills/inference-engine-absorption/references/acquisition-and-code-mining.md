# Acquiring and mining reference engine code

Study material only. Clones live outside the engine repo; nothing is linked,
vendored, or added to the build. Read a mechanism, reimplement it in C11, gate it.

## Authenticate gh without a terminal prompt

```bash
PY="C:/Users/eman5/AppData/Local/Programs/Python/Python311/python.exe"
export GH_TOKEN=$("$PY" "C:/Users/eman5/.hermes/vault/vault.py" get github.token)
gh auth status          # expect: Logged in to github.com account ...
```

Never echo the token. `gh auth status` may report not logged in while `gh` still
works for public reads after `GH_TOKEN` is exported from the vault.

## Find engines by date and topic

```bash
gh search repos 'llm inference created:>YYYY-MM-DD stars:>50' --limit 10 \
  --json fullName,description,stargazersCount,language,createdAt
gh search repos 'topic:llm-inference' --limit 10 --json fullName,description,stargazersCount
gh search repos 'topic:speculative-decoding created:>YYYY-MM-DD stars:>20'
```

Use topic filters plus a creation-date or star floor; a bare keyword search returns
noise. Pipe JSON through a small Python print rather than dumping full records.
Decisions:

- C/C++ local engines → highest value: their quant kernels and memory paths map to C11.
- Python serving engines → algorithms only (scheduler, cache policy, spec strategy).
- Tutorials/benchmark repos → knowledge, not code; record them in the catalog but do
  not clone unless a specific artifact is named.

## Clone into a study-only tree

```bash
mkdir -p ~/WuBu/research/engine-sources && cd ~/WuBu/research/engine-sources
for spec in owner/repo owner/repo2; do
  name=$(basename "$spec")
  [ -d "$name/.git" ] && continue
  timeout 150 git clone --depth 1 --quiet "https://github.com/$spec.git" "$name"
  [ -d "$name/.git" ] || { echo "FAIL $name"; rm -rf "$name"; }
done
```

Per-clone timeout keeps one large repo from stalling the batch. Verify with a
directory listing and a source-file count per repo (`.c/.cc/.cpp/.cu/.h` vs `.py`).
If an interrupt moves the loop into a background job, poll that job and count `.git`
directories; do not relaunch clones that already landed.

## Mine the source, not the README

Fan out read-only agents, one per repo family (local C/C++ engines, speculative
decoding, mainstream serving). Give each agent:

- the gap register path and the source index path;
- the full list of already-recorded mechanisms to avoid duplicate gaps;
- an exact absolute report path and a short structured output schema;
- the rule: exact file path and symbol, claimed numbers, target fit, gap id or why new;
- the rule: report only what the source shows, not what marketing text claims.

Verify each report file exists and read it before trusting a summary; summaries are
self-reports. Merge, deduplicate, then add gaps and update the index.

## Keep the catalog durable

Copy the gh-derived catalog into the repo's `docs/research/engine-sweeps/` and add a
line to the source index stating the clones are study-only. Scratch is pruned; a
catalog that only exists in chat or scratch cannot guide a later session.
