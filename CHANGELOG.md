# Changelog

Notable changes per release. Dates are the commit date, not the upload date: `0.1.0` is
tagged `v0.1.0` and reached PyPI on 2026-08-14.

The format is loosely [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [semantic versioning](https://semver.org/) once `1.0.0` ships. Before
then, the `Store`, `Embedder` and `LLM` protocols may change in a minor release.

## [Unreleased]

### Fixed

- **`memory_stats` keeps the missing-embedder-record warning for as long as the server
  runs (#354).** The warning that a store's `<db>.embedder.json` was missing or unreadable
  goes to standard error, which an MCP client over stdio keeps in a log nobody reads, and
  it is raised once, because the open writes the record again. `Memvara` now keeps what the
  open found as `embedder_notice`, and `memory_stats` shows it on an `embedder record:`
  line: that the record was missing or unreadable, which embedder the new record names,
  whether it could be written, and that `reembed()` rebuilds the vectors if that embedder
  did not write them. The line names no path, and a store whose record was in order, a
  store without vectors and a hosted deployment show nothing new. `ToolContext` gains an
  optional `embedder_notice` field, so code that builds one is unchanged.

## [0.21.1] — 2026-12-19

This release changes only text: the packaged skill and the help of `memvara-mcp init`. No
code path, stored format or MCP tool changes, and the local SQLite store stays on schema 17.

### Fixed

- **The packaged skill describes the npm package as it is.** Its integration reference said
  there is no npm client, that `require("memvara").implemented` is `false`, and that there
  is no `npx`. The npm package has been the `npx memvara` command since npm 0.1.0: it
  connects an MCP client that only speaks stdio to the hosted server, and it exports
  nothing. Both copies of the skill change together, and each of the seven plugin
  repositories gets the change at its next sync.
- **`memvara-mcp init --help` no longer calls the npm package a placeholder.** It now says
  the npm package is a stdio bridge to the hosted server with no equivalent of `init`.
- **A hook test no longer fails because its date has passed.** It stored a claim expiring
  on 2026-10-31 through the real store, which refuses an expiry in the past, so it failed
  on every run after that day. The expiry is now in 2099.

## [0.21.0] — 2026-10-13

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store stays on schema 17, so
opening an existing store needs no migration. This release makes a store that drops its
vectors give the space back to the disk. It adds a member to the `Store` protocol, which
the version policy in `docs/RELEASING.md` makes a minor release before 1.0. No MCP tool is
added or renamed.

### Added

- **`SQLiteStore.compact()`, and an optional `compact()` member on the `Store` protocol.**
  It runs SQLite's `VACUUM` and a truncating checkpoint, so the free pages inside the
  database file go back to the disk. It needs free disk of up to about twice the compacted
  database's size, and a writer in another process fails with "database is locked" if it
  waits on it for more than five seconds. When SQLite refuses, or another connection keeps
  the file from shrinking, it warns with a `UserWarning` instead of raising. The member is
  listed in `memvara.store.base.OMITTABLE`, so a third-party store without it keeps
  working. `isinstance(your_store, Store)` turns `False` for a backend that implemented
  every other member; `docs/UPGRADING.md` says what to check instead.

### Changed

- **Dropping a store's vectors now shrinks the database file.** Opening a store with
  `Memvara(path, embeddings=False, reembed=True)` deleted its vectors but left the file its
  old size, because SQLite reuses freed pages and never gives them back by itself. Every
  `reembed()` that removes stored vectors, to keep none or to re-embed with another model,
  now ends by calling the store's `compact()`. A store written by memvara-code went from
  60.5 MB to 13.2 MB, with all 7,174 claims still there.

## [0.20.0] — 2026-10-05

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store stays on schema 17, so
opening an existing store needs no migration, and the `Store`, `Embedder` and `LLM`
protocols do not change. This release removes code nothing in the library used:
`RemoteStore`, three internal consolidation functions, `PredicateRegistry.superseded_by()`
and `encryption.export_key()`, each listed below with what to call instead. It adds two
options: `Memvara(path, embeddings=False)`, a store that keeps no vectors, and a local
selector, so a ranked read can run without a model provider. No MCP tool is added or
renamed.

### Added

- **`Memvara(path, embeddings=False)` opens a store that keeps no vectors.** It never
  builds or loads an embedder, writes no vector for any claim or turn, and finds things by
  text alone: `search()` and `recall()` run their keyword leg and skip the vector leg.
  It is for a caller that reads its store by subject and predicate and never searches by
  meaning, such as memvara-code, where vectors were about half of every store. What
  compares vectors works differently in this mode. `add()` skips its near-duplicate check,
  so a restated turn reaches extraction, which costs a model call when one is configured;
  the fact is still collapsed when it is reconciled. `reject_ungrounded="auto"` has no
  embedder to vouch for a paraphrase, so it is the lexical check alone. The merge step of
  `consolidate()` merges nothing, `advise_replacements=True` is refused, and the CrewAI
  backend refuses such a store. A store that already
  holds vectors is refused until they are dropped with
  `Memvara(path, embeddings=False, reembed=True)`, and a store written without vectors is
  refused by an embedder until it embeds everything with `reembed=True`. The store's
  `.embedder.json` records `"none"`, and `embeddings=False` with `api_key=` is a
  `TypeError`. `memvara.embed.NoEmbedder` is the embedder such a store holds.
- **A ranked read can run without a model provider.** `memvara.select.LocalSelector` is
  a second `Selector`: it scores the ranked stage's candidate turns with a cross-encoder
  in this process, turns each score into a probability with a calibration measured on
  labelled data, and keeps the turns that reach a threshold. It needs the `rerank` extra,
  sends nothing anywhere, and gives the same answer every time for the same input.
  `Memvara(read_selector=LocalSelector())` uses it. With no arguments it loads
  `memvara/selector-minilm-l6`, a model memvara publishes on Hugging Face: the stock
  reranker fine-tuned on LongMemEval's gold labels, pinned to a commit, with its
  calibration built in. Design:
  `docs/superpowers/specs/2026-10-01-local-selector-design.md`. Its reads are counted as
  `retrieval.local_query`, `retrieval.local_select_ms` and `retrieval.local_fallback`,
  never as the model series a quota sums. After the turns it keeps, a local selection
  shows the other candidates in its own model's order, through the optional
  `select_ordered()` method; a model selection's order is unchanged. On 191 LongMemEval-S
  questions, a model fine-tuned on gold labels put 0.928 of the answer-bearing turns in a
  720-token block this way, against 0.905 with the reranker's order and 0.958 for the
  model selector.
- **`memvara-mcp` can rank reads locally.** `MEMVARA_SELECTOR=local` builds a
  `LocalSelector` and the cross-encoder reranker in front of it, for ranked reads only, so
  `memory_recall`'s `ranked` argument works with no key. It loads
  `memvara/selector-minilm-l6` from Hugging Face on first start, unless
  `MEMVARA_SELECTOR_MODEL` names a trained model directory. It is an opt-in, not a
  replacement for a model selector: judged on 199 LongMemEval questions it answered 165,
  against 162 with no selector and 171 with the model selector. Both settings are refused
  under `MEMVARA_MODE=cloud`. The `ranked` description and the server instructions now say
  a server may rank without a model call.

### Removed

- **`memvara.store.remote.RemoteStore` is removed.** It was a `Store` that sent its calls to
  a hosted deployment. Nothing in the library constructed it, and most of its methods raised
  `NotImplementedError`, because the hosted API has no endpoint for them. Cloud mode does
  not change: it builds `RemoteMemvara`. Code that imported the module should use
  `Memvara(api_key=...)` or `Memvara.connect()`. `docs/UPGRADING.md` has the details.
- **The module functions `decay()`, `merge_duplicates()` and `promote()` in
  `memvara.consolidate` are removed.** They were internal and not exported. The
  `Consolidator` methods with the same names are the public API and do not change.
- **The npm package `memvara` no longer has a `main` module.** It shipped an `index.js`
  and `index.d.ts` whose only job was to return an object saying the package is a command,
  not a library. They are removed, with the `main`, `types` and `sideEffects` fields, so
  `require("memvara")` now fails with Node's own `MODULE_NOT_FOUND` error. The `memvara`
  command does not change. This reaches npm with the next npm release, which has its own
  tag (`docs/RELEASING.md`, "The npm train"); npm 0.1.1, the version published when 0.20.0
  was cut, still has the module.
- **`PredicateRegistry.superseded_by()` is removed.** Read
  `registry.spec(predicate).supersedes` instead, which is what it returned.
- **`memvara.store.encryption.export_key()` is removed.** Call
  `resolve_key(create=False)` instead, which is what it called.
- **`memvara.server.init.skill_text()` no longer takes an `agent` argument.** It already
  ignored it.
- **The `dev` extra no longer installs `pytest-asyncio`.** No test used it: the async
  tests call `asyncio.run`.
- **The demo harness no longer has a Supermemory arm.** `--arm-supermemory` and the
  `--supermemory-*` flags are gone. The arm had never been run, because it needed an
  account nobody here has. The Supermemory importer, `memvara.compat.supermemory_import`,
  does not change.

### Changed

- **Smaller internal cleanups, with no change in behaviour.** The `search()` overload for
  `include_episodes=True` is gone, because the overload for `include_episodes: bool`
  already gives the same type. `RemoteMemvara` and `AsyncRemoteMemvara` share their request
  helpers through one base class. Long docstrings and comments in `memvara/redact.py`,
  `memvara/retrieve/hybrid.py`, `memvara/llm/` and `memvara/write/reconcile.py` are
  shorter, and the measurements they held are now in `docs/BENCHMARKS.md`,
  `docs/INTERNALS.md` and `docs/DEPLOY.md`.
- **`RekeyReport`, `MergeReport` and `SplitReport` print in the standard dataclass form.**
  For example, `MergeReport(scanned=1, moved=1, written=0, merged=0, retired=0,
  dry_run=True)` instead of `<MergeReport ... dry-run>`. The fields do not change.
- **`memvara login` and `memvara-mcp init` list the options they accept when given an
  unknown one,** as `memvara logout` and `memvara whoami` already did.
- **The mem0 and Supermemory importers accept a timestamp that ends in a lower-case `z`.**
  A timestamp that parsed before still parses.
- **More internal cleanups, with no change in behaviour.** The Anthropic and OpenAI
  backends share one implementation of `extract`, `resolve_predicate`,
  `classify_predicate` and `judge_replacement`, and the requests each one sends are
  unchanged. The three command-line option parsers are one. The search tokenizer and the
  full-text query builder share one regular expression, which keeps exactly the
  characters they kept before. The ranked read stage counts its failures through the same
  counter as the other stages, with the same counter names and values.
- **Two internal names changed.** `memvara.aio.NOT_WRAPPED`, an empty set, is removed, and
  `memvara.retrieve.temporal.rank()` no longer takes `half_life_days` or `floor`, which no
  caller passed. Neither is exported from the package.
- **`telemetry.rank_correlation` uses `statistics.correlation`.** Every documented and
  tested value is the same. On arbitrary input, a result can differ from before in the
  last bit of the floating-point value.

## [0.19.0] — 2026-10-01

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store stays on schema 17, so
opening an existing store needs no migration. The `Store` protocol changed in one place:
`batch()` takes an optional keyword-only `tenant`, so a store can lock one tenant instead of
the whole database. A third-party store does not have to change its signature, because the
library calls a `batch()` that does not declare the keyword as it always did, and
`SQLiteStore` accepts the keyword and ignores it. One behaviour changed:
`erase_claim(sources=True)` erases only source turns of the claim's own tenant, and a
third-party store that erases a source turn of another tenant should stop doing that too.

### Changed

- **`Store.batch()` takes an optional `tenant`, so a store can lock one tenant.**
  `Store.batch(*, tenant=None)` is new on the `Store` protocol. `Memvara` passes the tenant
  whenever everything a batch reads and writes is in one tenant, which covers `remember()`,
  `add()`, `supersede()`, `delete()`, `forget()`, `forget_matching()`, `link()`, `erase()`,
  the expiry sweep, consolidation, the backfills and the document writes. It passes `None`
  for `reembed()` and for a write that names two tenants. `SQLiteStore` and `RemoteStore`
  accept the keyword and ignore it. A third-party store whose `batch()` lacks the keyword
  keeps working: the library reads the signature and calls it as `batch()`, which includes a
  wrapper that only takes `**kwargs`. All the call sites now go through
  `memvara.store.transaction(store, tenant)`, and `memvara.store` exports `sole_tenant()`.
  memvara-cloud #298 uses this for a per-tenant Postgres lock.
  `docs/UPGRADING.md` has the details for a store that implements the protocol.

### Fixed

- **`erase(claim_id, sources=True)` no longer erases a source turn of another tenant.**
  `SQLiteStore.erase_claim` erased the claim's uncited source turns by id, whatever their
  tenant. A claim can cite a turn of another tenant, through a hand-built `Claim` whose
  `sources` name its id or a hand-built `Episode`, so a tenant could delete another tenant's
  text by citing it and erasing its own claim. Only turns of the claim's own tenant are
  erased now, and the claim's tenant is what `erase()` passes to `Store.batch()`.

## [0.18.0] — 2026-09-29

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store stays on schema 17, so
opening an existing store needs no migration. The `Store` protocol changed in three places,
and a third-party store has to follow them: `occupied_slots` takes a keyword-only `scopes`,
`find_episode_by_hash` takes a keyword-only `at`, and `candidate_ids`, `lexical_search` and
`vector_search` take a keyword-only `valid_during`. Connected MCP sessions keep the old
tool arguments until they reconnect, so an open editor session does not offer
`valid_during` on `memory_search` and `memory_recall` until then.

### Added

- **A read can ask for the facts that were true at any time during a period.** `search()`
  and `recall()` take `valid_during=(start, end)`, on the library, the hosted client and
  the async client, and the MCP tools `memory_search` and `memory_recall` take
  `valid_during: {"start", "end"}`. A fact counts when it started on or before `end` and
  had not stopped by `start`, so a value that held from 3 to 10 March is returned for
  March, where `valid_at` on 31 March leaves it out. It moves the world clock only: it
  cannot be combined with `valid_at` or `as_of`, and `known_at` still sets the belief
  clock. The window is applied inside the store, before `k` (invariant 7), on the claim
  searches only; the turns and the graph leg read its end as `valid_at`. `recall()`
  names both days in its header and lists as history the values that ended before the
  period. On the MCP tools an end given as a date alone includes that whole day. The
  `Store` protocol's `candidate_ids`, `lexical_search` and `vector_search` take a
  keyword-only `valid_during`, passed only on a windowed read (`docs/UPGRADING.md`). A
  hosted deployment from before the field refuses a windowed read with a 422. #234.
- **The benchmark readers take `--timeout SECONDS`.** It sets how long the Anthropic or
  OpenAI client waits for one request; without it the client library's default applies.
  The report header prints it. It is not part of the checkpoint key, so a rerun with a
  longer timeout replays the answers it already has. It is shared by `demo/harness.py` and
  the `bench/` runners.
- **A hosted demo run can write its scopes now and read them a day later.**
  `demo/harness.py --memory hosted --write-only` writes every scope the two memvara arms
  read, records each in the run's manifest, and exits without building a reader. A later
  run with the same `--hosted-run-id` reads them. The hosted service extracts claims in the
  background and does not say when it has finished, and a run that read its scopes
  straight away on 2026-09-23 found no claims in them.
- **The answer-quality demo has recorded runs with a model as the reader.** Three runs
  from 2026-09-28 are in `demo/runs/`, with Qwen3.8-27B as reader and judge, at both corpus
  sizes, against the hosted service. `memvara_structured` scored 80% at scale 1 and 75% at
  scale 10, where `naive_rag` fell from 75% to 35%. The plain `memvara` arm's rows are not
  a result, because its hosted scopes held almost no extracted claims when they were read.
  `demo/README.md` and `docs/BENCHMARKS.md` have the tables and what they do not show.

### Changed

- **Query rewrite reads a question's date range as a period, not at its last second.** A
  question about March read the store as of 31 March, 23:59:59, so a value that held only
  from 3 to 10 March was not returned. The claim searches now read the whole range, up to
  the moment of the read at the latest, which also means a range that includes today is
  read from its start rather than as a present-tense read. The turns and the graph leg
  still read the range's last second when it is in the past. `Rewrite.valid_during`
  records the window used, and the `memory_search` line says "this includes what was true
  at any time in that range". A hosted deployment from before the field sends no window
  and keeps its old sentence. #234.
- **A value written in a session, or by an agent, no longer ends the user-wide value.** It
  is a local value: it answers inside that session or agent, and the user-wide value stays
  live for every other reader. Before, a session-bound or agent-bound write of a
  single-valued fact such as `lives_in` ended the user-wide value for everyone, while only
  that session or agent could see the new value, so every other session and the user level
  were left with no value at all. A new value now ends only the values stored at exactly
  its own scope (`Reconciler._at_scope`), so a user-level write no longer ends a session's
  or an agent's own value either. A present-tense read takes a single-valued fact from the
  narrowest level of the reader's chain that holds one, which is how a repository's own
  value already hid the user-wide one (`memvara/retrieve/shadow.py`). Reads at another
  instant, `count()`, `get()` and `why()` are not shadowed. A retraction closes only the
  values its writer can see: a session's retraction still ends the user-wide value it
  reads, but a user-level retraction, named or naming no value, no longer ends a
  session's or an agent's value. `forget()` and `history()` at a broad scope still reach
  down into a session. Claims that a session-bound write
  ended before this release stay ended; restate the value to restore it
  (`docs/UPGRADING.md`). `Store.occupied_slots` takes a keyword-only `scopes` argument, and
  a store that implements it must accept it. #266 (B2).
- **The write receipt counts a repeated turn apart from a turn with no fact.**
  `WriteReceipt.skipped` is documented as the turns that carried no durable fact, and the
  MCP write summary showed it as `no-fact N`. But tier 0 also added to it for every turn
  it recognised as a repeat: an exact repeat of a stored turn, and a turn worded like a
  stored claim and dated at or after it begins. Those turns carry a fact that is already
  stored, and the claims they restate are in `reinforced`, so a caller who wrote five
  restatements read `no-fact 5`. A new field, `WriteReceipt.repeated`, counts those
  turns, and `skipped` now counts only the turns the salience gate dropped. So
  `skipped` is lower on any write that held a repeat, and `skipped + repeated` is the old
  number. The summary line of `memory_add` and `memory_remember` reads
  `..., already-known N, repeated N, no-fact N (N model call(s))`, and `str(receipt)`
  adds `repeated=N` when it is not zero. The hosted client reads `repeated` from the
  receipt a deployment sends, and reads 0 from a deployment that does not send it yet;
  such a deployment still counts its repeats in `skipped` (`docs/UPGRADING.md`).
  `bench/evalkit.py` reports the repeated turns on a row of their own. #439.
- **A hosted demo read refuses scopes younger than `--min-scope-age` hours, 24 by
  default.** It also refuses a scope the write step never finished, instead of writing it
  and reading it at once. The report prints each scope's age and claim count at read time,
  and says the wait is a fixed delay, not a confirmation that extraction finished. Pass
  `--min-scope-age 0` for the old one-step run. The write step records the minimum age it
  used, and a read asking for less is refused unless it passes `--override-min-scope-age`.
- **A hosted demo report flags a plain `memvara` scope the service barely extracted
  from.** When such a scope holds fewer claims than half the facts its structured sibling
  was given, the report names it in a warning and marks the `memvara` arm's rows
  `[NOT A RESULT]` in every results table.

- **`scripts/test_changed.py` runs the tests a change can affect, before you push.** It
  runs the changed test files, the tests that import a changed file (directly or through a
  `conftest.py` above them), the tests that name it in a string or match it with a pattern
  such as `*.md`, and the tests that failed last time, and it runs the full suite when a
  change touches something it cannot follow, such as a `conftest.py` or `pyproject.toml`.
  It runs them in parallel with pytest-xdist, which the `dev` extra now installs, and gives
  each run a base temporary directory of its own. It replaces running the full suite with
  coverage and mypy locally before every push; CI still runs all of that on every pull
  request, and again on `main` after each merge, where a failure now opens an issue in the
  private repository memvara/build-health. `docs/claude/working-here.md` describes the
  five testing tiers. None of it changes the library.

### Fixed

- **A session or agent bound inside a repository reads the global facts it writes.** A
  predicate declared global, such as `lives_in`, is filed at the writer's scope with only
  the project cleared, so a session inside a repository filed it at that session with no
  project. That level was not in the session's own chain, so `get_all()` and `search()`
  left the fact out and `why()` returned `None` for it. `Scope.ancestors()` now returns the
  project-less form of the reader's own session and agent after the project levels and
  before the user: for user u, project P, agent a and session s, the chain is (u, P, a, s),
  (u, P, a), (u, P), (u, a, s), (u, a), (u), then the tenant. The chain of a reader bound to
  no project, or to no agent and no session, is unchanged. #273 (B7).
- **A value a sibling session holds no longer hides the user-wide value from a
  repository's reader.** The check that lets a repository's own value hide the user-wide
  one asked whether the repository's slot held any live value, and a slot's key leaves out
  the session. So a value written by a session inside the repository hid the user-wide
  value from every other reader in that repository, who then read no value at all. The
  check now asks only about the levels of the reader's own chain.
- **The mem0 shim takes the calls mem0 2.x takes.** `memvara.compat.mem0.Memory` was
  written on the assumption that mem0 2.x moved every entity id into `filters=`. Compared
  with the real `mem0ai` package at 2.0.0 and 2.2.1, it was wrong in four ways, and each is
  fixed:
  - `add()` and `delete_all()` refused `user_id`, `agent_id` and `run_id` with `TypeError`,
    though mem0's own `add()` requires one of them. Both now take them and scope the call
    by them; `filters=` still works, and an id given both ways must agree. #359 (B80).
  - `search()` and `get_all()` refused a top-level entity id with `TypeError`, where mem0
    raises `ValueError`. They now raise `ValueError`, naming `filters=`. #359 (B80).
  - The shim lacked `close()` and the with statement, `get()`'s `score` key, and several
    arguments mem0's methods take. `close()` closes the wrapped `Memvara`, and `with
    Memory(...) as m:` calls it. `update()` takes mem0's `metadata=` and
    `expiration_date=`, and still refuses with `Mem0CompatError`. `add(timestamp=,
    expiration_date=)`, `search(reference_date=, show_expired=True)` and
    `get_all(show_expired=True)` are refused with `Mem0CompatError` naming the argument,
    because none has an honest memvara reading. `from_config()` takes mem0's
    `config_dict` and still refuses. #360 (B81).
  - `search()` and `get_all()` defaulted to `top_k` 10 and 100, where mem0 defaults to 20
    for both. Both now default to 20. #361 (B82).
- **CrewAI can save through `MemvaraStorage` at crewai 1.10.1, the declared floor.**
  CrewAI 1.10.1 takes `storage.write_lock` around its writes, though the `StorageBackend`
  protocol does not declare it, so every save raised `AttributeError`. `MemvaraStorage`
  now provides a reentrant lock under that name. The adapter's own floor, which said
  `crewai>=1.0`, now says `crewai>=1.10.1` like the extra. #363 (B84).
- **`MemvaraStorage.search` returns the similarity CrewAI expects, so CrewAI consolidates
  a repeated memory.** It returned memvara's fused ranking score, on which an exact
  duplicate scored 0.50, below CrewAI's consolidation threshold of 0.85, so remembering
  the same sentence twice left two live copies. Each result is now scored by the cosine
  similarity of CrewAI's query vector to the record's stored vector, in [0, 1], which is
  what CrewAI's `StorageBackend` contract says the score is. The candidates still come
  from memvara's hybrid retrieval; they are now returned in order of that similarity, and
  `min_score` is compared with it. `docs/UPGRADING.md` covers a direct caller of
  `search()`. #364 (B85).
- **The hosted client reads the lists a write receipt fills to say what the write did.**
  `accumulated`, `disputed`, `collapsed`, `retyped`, `agentic_fallback` and
  `proposals_refused` were never read from a hosted receipt, so a write through
  `RemoteMemvara` reported them empty, and a server in cloud mode left out the notes
  `memory_remember` writes from them: a value added beside live ones, a weaker value
  stored beside a stronger one, a value closed at the instant it began, and a fact
  re-filed under another memory type. `hydrate.receipt` now reads each one, and a
  deployment that does not send one still hydrates, with it empty. The hosted service
  itself does not send them yet; until memvara-cloud's renderer does, a hosted receipt
  still reports them empty. #334 (B52), this repository's half.
- **A write receipt read through the hosted client reports `ungrounded` and `polluted`.**
  The deployment sends both counts, and `RemoteMemvara` never read them, so a hosted
  receipt always said 0: a caller could not tell that the write refused claims an
  extraction model proposed, and a server in cloud mode never wrote the note about
  ungrounded claims. Both are read now, and a deployment that does not send them still
  hydrates, with 0. #335 (B53).
- **Recall logs a line when nothing is configured and when nothing matches.** Both
  outcomes were reported only on the status line, and Codex, Copilot and OpenCode show
  none, so on those hosts a missing store and an empty answer left the same trace: no
  reply and no log line. Recall now writes `skipped=not configured` or `recalled=0
  repeats=N` to `~/.memvara/.hooks/recall.log`, the same shape as the line a recall that
  injected something writes. When nothing new matched but the standing preferences
  changed, the line adds what was injected: `injected=<N>c standing=updated`. #338 (B56).
- **A retraction far less confident than the value it names no longer ends it.** A new
  value closes the value on record only when it is worth at least half as much
  (`AUTHORITY_SHARE`); below that both stay and the write reports a dispute. A retraction
  skipped that rule, so a model's retraction at confidence 0.05, read from a turn, ended a
  fact the user had stated at 1.0. A retraction now faces the same rule. Below half, the
  value stays live, the retraction is kept only as its tombstone, and `receipt.disputed`
  reports a `Dispute` whose new field `retraction` is true. `memory_add` says so in a
  note that names `memory_end` and `memory_forget` as the tools that close the value. `remember(polarity=-1)` at its default confidence of 1.0
  and the fast path's retractions at 0.95 are not affected. #307 (B30).
- **A backdated retraction's tombstone is no longer returned by reads of the past.** A
  retraction written with a `recorded_at` in the past stored a tombstone closed on both
  clocks at the moment of the call rather than at its own `recorded_at`, so
  `get_all(as_of=...)` and `search(..., as_of=...)` at an instant between the two
  returned it as a live negative claim. The tombstone now closes both clocks at the
  instant its write is recorded, so no read at any instant returns it. #317 (B45).
- **Sending the same retraction dated in the future again is a repeat.** The retracted
  value stays live until the retraction's date, so every repeat still found it, ended it
  again at the same instant, wrote one more tombstone and reported the value ended in
  its receipt. A repeat now reinforces the tombstone on record and reports nothing ended,
  as a repeat of a retraction dated now already did. A retraction dated sooner still ends
  the value sooner. #349 (B69).
- **Writing the same value twice for a period that is already over stores it once.**
  With Paris live from March, `remember("user", "lives_in", "Rome", valid_from=January)`
  stores Rome from January to March. Writing it again stored a second, identical Rome
  claim, and a read of February returned Rome twice. The second write now reinforces the
  claim on record, reports it under `reinforced` and stores nothing. The same holds for a
  value written twice with the same `valid_to`. #351 (B70).
- **A write that overlaps part of a stored period stores only the part not yet held.**
  With Rome stored for January to March, `remember("user", "lives_in", "Rome",
  valid_from=February, valid_to=April)` stored a second Rome claim for February to April,
  and a read of 15 February returned Rome twice. The write now reinforces the stored claim
  for the overlap and stores Rome only for March to April. A write that spans both sides
  of a stored claim is stored in two pieces, one before it and one after it, and more
  stored claims can leave more pieces. Each piece is a claim of its own that cites the
  write's sources, and no stored claim is rewritten. A write whose whole period stored
  claims hold between them is a repeat of each of them and stores nothing. The receipt
  lists the pieces in `added` and the stored claims reinforced for the overlap in
  `reinforced`, each in the order of their periods. Only a stored claim of the same value
  that the writer can see and the store still believes counts, as for #351. A write that
  closes a different value in a single-valued slot closes it exactly as it did when it
  was stored whole, at the write's own start. Two related cases change with it: a write
  that outlasts a live claim written with an end still to come stores the period after
  that end instead of dropping it, and the same write dated in the future, made twice, is
  now a repeat. A caller's write that names an expiry and finds its value live in its own
  scope is still a repeat of that claim. `ReconcileResult` has a new field, `also`, that
  carries the further pieces and the reinforced claims. Two callers that keep one claim
  per write choose among them: under agentic extraction, a link proposed for a write
  stored in pieces lands on the claim in force at the time of the write, and the mem0
  importer keeps the last piece, the one still open, so a later UPDATE or DELETE closes
  it. #435.
- **The rule for a backdated write that closes other claims is now stated.** A retraction
  or a new value written with a `recorded_at` in the past closes what it displaces at the
  moment of the call on the belief clock: with `close="retired"`, the displaced claims are
  retired at the time of the call, not at the write's `recorded_at`. The belief clock
  records what the store believed and when, so what it believed in the past is never
  rewritten. Only a retraction's own tombstone sits at its `recorded_at` (#317).
  `supersede()` and `remember(replaces=...)` are the exception, because they take the
  closing instant as an argument (`at`, which defaults to the new claim's `recorded_at`
  for a retirement). Nothing changes in behaviour; the rule is now in
  `docs/INTERNALS.md`, `docs/claude/memory-model.md` and the `remember()` docstring, and
  tests pin it for a retraction and a supersession. #436.
- **The benchmark refuses a `--timeout` of NaN or infinity.** `bench/evalkit.py` checked
  `timeout <= 0`, which a NaN passes, so `--timeout nan` reached the reader's client as its
  timeout. It now asks for a finite number of seconds above zero, and so does
  `bench/extract_cost.py`'s `--timeout`, which had no check at all. #431.
- **Malformed output from an extraction model is dropped, not raised on.** A backend that
  does no validation of its own could return an item that is not an object, a
  `source_index` that is a list, an infinite polarity, a confidence of `10**400`, or a
  reply that is not a list at all. `add()` raised on each, and the fast path's facts from
  the same call were lost with it. The write path now drops such an item, or the whole
  reply when it is not a list, before anything else reads it, and returns a receipt. This
  holds when `extraction_chunks` cuts a long turn into pieces, too. #303.
- **A claim with no subject, or with an object that is not text, is dropped.** One with no
  subject used to be filed under `user`, where it could end the user's own value, and an
  object that was a list was stored as its Python text, such as `['Porto']`. A subject
  or an object that is a finite number is still stored as its text. #306.
- **A claim dropped as ungrounded costs no model call and teaches no predicate.** The
  grounding check now runs before a new predicate is acquired, so a dropped claim no
  longer spends an acquisition call or takes one of the 200 learned-predicate slots.
  #305.
- **A confidence that is not a finite number is read as the default, 0.7.** NaN used to be
  read as 0.0, a guess that could displace nothing, and infinity as 1.0.
- **An open that refuses a store's embedder leaves an older store file as it was.**
  `SQLiteStore` upgrades a file an older version wrote as it opens it, and commits the
  upgrade; `Memvara` then checked its embedder and refused one of another width. So the
  refused file had already been upgraded, and the release that wrote it could no longer
  open it. The width check now also runs before the upgrade: `SQLiteStore` takes a new
  keyword, `before_upgrade`, which it calls with the width of the stored vectors before it
  writes anything to an older file, and `Memvara` refuses there with the same
  `EmbedderMismatchError`. This covers an embedder you pass and the default one.
  `reembed=True` still upgrades the file and re-encodes it. #300.
- **A store whose open fails closes its database connection.** A store refused because a
  newer version wrote it released its lock but left its SQLite connection open until
  garbage collection, so on Windows the caller could not delete or replace the file, and
  Python 3.13 warned about an unclosed database. #301.
- **A model reply with thousands of invented predicates no longer stalls a write.** Past
  the cap of 200 learned predicates, each new spelling is folded onto the nearest known
  predicate as an alias. Each alias rebuilt the registry's whole index, and each search
  for the nearest predicate read every alias again, so one `add()` took time that grew
  with the square of the number of invented spellings: 100 to 130 seconds for 5,000 on a
  laptop. An alias is now added to the index in place, and each predicate's words are kept
  once, so the same write takes about 6 seconds. The model is still called 201 times,
  and every predicate resolves as before. #309.

- **A hook answers a payload nested too deeply to decode as it answers an empty one.**
  `json.loads` raises `RecursionError`, not `ValueError`, on nesting deeper than
  Python's recursion limit, and neither reader of a hook's stdin caught it. So a payload
  such as `{"prompt": [[[...]]]}` 100,000 levels deep crashed the body of every hook.
  The exit code stayed 0, but the hook printed nothing: session start gave the model no
  memories and showed no status line. The only trace was a `failed hook=... RecursionError`
  line in `~/.memvara/.hooks/hooks.log`. `payload()` in `plugin/hooks/lib/ipc.py` and
  `read_event()` in `plugin/hooks/core/envelope.py` now read such a payload as an empty
  one. #346 (B64).
- **`memory_recall` refuses `ranked` without conversation turns as an argument error.**
  `ranked=true` needs turns to rank, so it takes `include_episodes=true` and no
  `memory_types`. The library refused the other combinations with a `ValueError`, which
  reached the model through the server's catch-all as `memory_recall failed: ValueError:
  ...`, a Python exception rather than a mistake in its arguments. The tool now refuses
  them itself, before the store is asked, with a message that says which argument to
  change. #316 (B39).
- **`memory_add` no longer says a stored turn was not stored.** When extraction
  recognised no fact in a turn, the note said the turn "carried something extraction did
  not recognise and [was] not stored", right after the reply gave the turn's id.
  `memory_recall` with `include_episodes` returns that turn word for word: only the fact
  was not stored. A model that believed the note could send the turn again, which stores
  it twice, or tell the user nothing was saved. The note now says the turn was stored,
  that no fact was extracted from it, and that a recall with `include_episodes=true`
  finds it; the advice that follows it is unchanged. The packaged skill said the same
  thing in `references/write-and-correct.md`, and says what happens now. #353 (B73).
- **`memory_recall`'s description names only the arguments the server serves.** It
  said that the tool rewrites the query "(query_rewrite)" and that "ranked and synthesize
  each add one more call". A server started with `MEMVARA_FEATURE_QUERY_REWRITE=0` or
  `MEMVARA_FEATURE_SYNTHESIS=0` removes that argument from the schema, so a model that
  followed the description was refused with `unknown argument(s)`. The description now
  drops each argument its switch removes, and with query rewrite off it no longer says
  the query is rewritten. With every feature on, it reads exactly as before. #295 (B19).
- **Two defaults stated in tool descriptions are declared in the schema.**
  `memory_recall.include_episodes` ("Default false") and `memory_remember.extractor`
  ("Defaults to 'api'") had no `default` in their input schemas; each handler supplied
  the value itself. Both schemas now declare it, so `tools/list` shows it to a client and
  the validator fills it, and the handlers read the filled value. Behaviour is unchanged:
  an empty `extractor` is still read as `api`. #296 (B20).
- **The plugin's approve hook lets the two document readers run without a prompt.**
  `memory_get_document` and `memory_list_documents` only read, and the server marks both
  `readOnlyHint`, but they were missing from the hook's list of read-only tools
  (`READ_ONLY` in `plugin/hooks/approve.py`). So the host asked the person every time an
  agent read a stored document. The list now matches the server's read-only tools
  exactly, and a test fails if the two ever differ. #267 (B3).
- **The plugin's hooks find a local store configured in Codex's, Cursor's or OpenCode's
  own MCP config.** The hooks read the store's variables from the client's config, and
  they read only JSON with the servers under `mcpServers` and the variables under `env`.
  Codex keeps its servers in `~/.codex/config.toml` under `[mcp_servers.<name>]`, Cursor
  in `~/.cursor/mcp.json`, which the hooks did not read, and OpenCode under `mcp` with the
  variables under `environment`. On those three hosts session start and recall behaved as
  if nothing were configured, and said nothing, so memory was absent from every session.
  The hooks now read all three shapes, and Cursor's record lists `~/.cursor/mcp.json`. On
  Python 3.10, which has no `tomllib`, a small reader in `plugin/hooks/lib/toml_servers.py`
  reads the tables and the string values the hooks need from Codex's file. Agentic
  capture had its own copy of the old reader, so on Codex and OpenCode it started the
  memvara server with the hook's own interpreter and without the store the client names;
  it now reads the same blocks. A hosted install was not affected. #341 (B59).
- **A reply that quotes a caller's argument quotes at most 80 characters of it.** A
  refusal quoted the whole value it refused, and the reply to a read that found nothing
  quoted the whole query, so a long argument was copied into the model's context a second
  time: `memory_recall` with a `k` of 100,000 characters was refused in 100,053
  characters, and `memory_search` for a 100,000-character query that matched nothing
  answered in 100,135. Every refusal from the argument checks now quotes at most 80
  characters of the value and adds `(shortened from N characters)`, and so do the no-match
  replies of `memory_search`, `memory_recall`, `memory_forget_matching` and
  `memory_end_matching`, a timestamp that cannot be read (whose parser message repeated
  the value), a claim id `memory_forget`, `memory_end` or `memory_why` cannot find,
  `memory_remember`'s `replaces`, and `memory_profile`'s query and bucket names. A string
  is cut before it is quoted, so an escape such as `\u2028` is never cut in half. A value
  of 80 characters or fewer is quoted whole, as before. #313 (B36).
- **A turn said again after its value ended is stored and extracted again.** `add()`
  skipped every turn whose text, role and scope matched a stored turn, because the content
  hash leaves out the time, and reinforced the claims the stored turn produced. When those
  claims had ended, nothing was stored. After "I live in Berlin.", "I moved to Paris.",
  and "I live in Berlin." again two days later, the store still said Paris, and "I like
  vasnu." said again after "I no longer like vasnu." left no like at all. Tier 0 now
  compares the turn with the latest copy of it dated at or before the turn. When every
  claim that copy produced has ended by the turn's time, the turn is a new statement: it
  is stored as a turn of its own and extracted, so Berlin is current again. A retry or a
  replay of a turn still converges on the rows it wrote the first time, because at the
  turn's own time its claims had not ended. A turn whose copy produced no claim, or only
  claims that were retired since, stays a repeat. `Store.find_episode_by_hash` takes a new
  keyword argument, `at`, and returns the latest matching turn dated at or before it; a
  store without `at` is still called without it. The nightly and weekly soaks, pinned to
  this bug, now pass every detector. #332 (B50).
- **A turn restating a stored fact with an earlier date keeps the earlier period.** Tier
  0 reinforced the stored claim before the reconciler saw the turn, so the fix for #283
  never reached `add()`: after `remember("user", "likes", "tea")` from April,
  `add("user likes tea")` dated January reinforced the April claim and a read at February
  found nothing. Two paths did this. A turn worded like the claim, and dated before the
  claim begins, now sends the claim's value, dated to the turn, to the reconciler, which
  stores it for the period before the claim begins, with no model call. A turn whose text
  is exactly that of a turn said later is no longer taken for that turn: it is stored and
  extracted, and its earlier date is kept the same way. #318 (B46).
- **A test run given paths from several folders keeps `tests/adversarial`'s
  `conftest.py`.** Given a path in a subfolder of `tests/adversarial`, then a whole file
  outside it, then a file directly in `tests/adversarial`, pytest 9.1 collected the last
  file without that folder's fixtures, and its tests errored with "fixture not found".
  The root `conftest.py` now groups the paths a person gives by folder. A run given no
  paths keeps the order of `testpaths`. #430.
- **The test of Ctrl-C during a store open no longer fails when the interrupt is lost.**
  An interrupt that landed in a finalizer was dropped, so the open waited its whole 5
  seconds and raised `StoreInUseError`, which the test read as a failure. The store was
  behaving correctly. The test now raises the interrupt only inside the lock loop and
  sends it again until the open ends. `docs/INTERNALS.md` now says Python loses an
  interrupt that arrives while it runs a finalizer, and that a second Ctrl-C then ends the
  wait. #441.

## [npm 0.2.0] — 2026-12-19

The npm package versions independently of the Python one and ships on an `npm-v*` tag
(`docs/RELEASING.md`, *The npm train*). This is the first npm release since 0.1.1 on
2026-08-26. It is a minor release because `require("memvara")` stops working; running the
`memvara` command does not change.

### Changed

- **The package no longer has a `main` module.** The `index.js` and `index.d.ts` that
  returned an object saying the package is a command, not a library, are removed with the
  `main`, `types` and `sideEffects` fields. `require("memvara")` now fails with Node's own
  `MODULE_NOT_FOUND` error. This was recorded under Python 0.20.0, and reaches npm here.
- **The sign-in hints name `memvara-mcp login` without `--project NAME`.** The bridge's
  `--help` text, its sign-in failure message and its README told people to run
  `memvara-mcp login --project NAME`. The Python CLI no longer needs the project name.
- **The README links client setup at `memvara.dev/docs/cloud`.** The old
  `memvara.dev/docs/agents` page moved.

### Fixed

- **The bridge no longer cuts off a long reply when its input ends.** `npx memvara` called
  `process.exit()` as soon as stdin closed, and Node does not wait for a write to a pipe
  before exiting, so only the first 64 KiB of a reply still being written reached the
  client. A `tools/list` reply grew past that with the `valid_during` arguments of #234, and
  was cut off mid-string. The bridge now exits once stdout has flushed, or after five
  seconds if the reader stops reading without closing its end.

## [0.17.0] — 2026-09-28

This is a security release: it fixes twenty advisories, listed under "Security" below.
Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store moves to schema 17 on
its first open, which runs every migration step again once; a build older than this one
refuses a store this one has opened.

### Added

- **`bench/mutation.py` measures how many deliberate bugs in a module the tests catch.**
  It runs mutmut 3.8.0 in a throwaway clone of the checkout, selects the tests that import
  the module or a public name it defines, and reports a score per module with the diff of
  every mutant the tests missed. `bench/mutation_equivalents.toml` lists the mutants no
  test can catch, each with a reason, and they are left out of the score. The first run,
  on `memvara/write/reconcile.py`, caught 904 of 1,160 counted mutants, 77.9%, which is
  under the design's floor of 80%. `docs/claude/testing.md` describes the tool and where
  the missing tests are. mutmut is not a dependency of the package; install it to run the
  tool. The nightly step that runs it is not written yet.
- **The packaged skill says when a ranked read is worth its model call.** A ranked recall
  makes a model call whenever it has turns to rank, so the skill tells an agent to try an
  ordinary recall first and to ask for a ranked one only when the right conversation came back with the
  answering turn buried and the answer rests on what somebody said. It also says what to
  do after each outcome the last line of an unranked block can name: stop asking after
  `unconfigured` or `disabled`, tell the person after `key_rejected`, and answer from the
  ordinary read after `fallback`. Both copies of `SKILL.md` change together, and
  `tests/test_init.py` checks that the guidance stays. Each of the seven plugin
  repositories gets a pull request with the change at its next sync, and the change
  reaches that repository when the pull request is merged. #171.
- **`scripts/test_changed.py` runs the tests a change can affect, before you push.** It
  runs the changed test files, the tests that import or name a changed file, and the tests
  that failed last time, and it runs the full suite when a change touches something it
  cannot follow, such as a `conftest.py` or `pyproject.toml`. It replaces running the full
  suite with coverage and mypy locally before every push; CI still runs all of that on every
  pull request, and again on `main` after each merge, where a failure now opens an issue in
  the private repository memvara/build-health. `docs/claude/working-here.md` describes the
  five testing tiers. None of it changes the library.
- **An adversarial test suite that tries to break memvara the way agents use it.** It
  lives in `tests/adversarial/`, with its support code in `tests/harness/` and its
  scenarios in `tests/scenarios/`, and `docs/claude/testing.md` describes it. This entry
  covers the suite's foundation and every part of it listed below. None of it changes
  the library.
  - **Tiers.** A test's tier comes from its folder. A plain `pytest` runs the fast tier,
    which includes the doctests in `memvara/`, and the new `--tier nightly`,
    `--tier weekly`, `--tier local` and `--tier quarantine` options select the others.
    The option works whatever paths a run is given.
  - **Skips need a reason on record.** A skip anywhere in the repository must match a rule
    in `tests/harness/skips.py`, or the run fails.
  - **Real processes.** The suite drives the MCP server as a real child process and runs
    the plugin's hook scripts the way each host runs them.
  - **Known bugs stay visible.** Each bug the suite finds lands at once as a strict
    expected failure that cites its issue.
  - **A reference model.** `tests/harness/model.py` is a small model of what a store must
    hold, over both clocks. A Hypothesis state machine runs random sequences of writes on
    a real store and on the model, and after every step compares every row and every read,
    including reads at past instants. `tests/harness/invariants.py` checks a store file
    for the damage a crash or a bad write leaves.
  - **Crash and concurrency tests.** A child process stops at one of ten named points
    inside memvara and is killed. The store it leaves behind must pass the integrity
    checks, keep every acknowledged write, and take the next write at once. Two handles,
    four threads and two real MCP servers share one store file. The nightly tier adds
    random server kills, a lock held past the busy timeout, and a full disk.
  - **Scripted agent sessions.** `tests/scenarios/` holds agent sessions written as JSON,
    in one format that the scripted layer runs now and the real-agent layer will run
    later: what the user says, the tool calls and hook runs a deterministic agent makes,
    and the gold the store and the answers must match. Fourteen scenarios cover learning
    a preference, the three kinds of correction, a flip-flop, a restatement, time travel,
    expiry, project isolation, a document, a bulk forget, read-only mode, a stored
    instruction and a pasted log. Each gold item is its own test, and each scenario must
    fail when memvara is switched off. Answers are compared with `phrase_in`, the
    benchmark's whole-word rule, which `benchmarks/agent_memory/normalization.py` now
    exports.
  - **Fakes for the services a client talks to.** `tests/harness/fakes/` stands in for
    the hosted `/v1` REST API and the hosted `/mcp` endpoint, each answered by a real local
    store, for an OpenAI-compatible model endpoint, and for the two agent executables the
    capture hook starts. A test can make any route fail, answer slowly or never answer,
    and each fake is checked by driving it with the real client code it stands in for.
  - **Documentation that must match the code.** `tests/adversarial/docs/` checks that the
    tool descriptions, the server's instructions and the packaged skill name only tools
    and arguments that exist in each configuration, that a default stated in words equals
    the schema's, and that each console script's help names what it accepts. Three kinds
    of drift it found are pinned as strict expected failures: #295, #296 and #297.

  - **Stores from old releases.** `tests/fixtures/stores/` holds a small store written by
    the first release of every shipped schema version, from v0.1.0 to v0.16.0, each with a
    golden record of what it holds. Each is opened with today's code, migrated, compared
    with its record and opened again, and a store from a newer version or another
    embedder must be refused. The nightly tier rebuilds the stores from their tags and
    kills a process in the middle of an upgrade. Three bugs they found are pinned as
    strict expected failures: #299, #300 and #301.
  - **Protocol and validator fuzzing.** `tests/adversarial/fuzz/` sends the MCP server
    input a correct client never sends: 500 pipelined requests with shuffled ids, ids of
    every JSON type, batches, deep nesting, huge integers, NaN and infinities, the string
    "false" for a boolean, lone surrogates, and calls that Hypothesis generates from each
    tool's own input schema. Every request must get exactly one reply, a refused call must
    change nothing in the store, and the server must still answer a ping afterwards. The
    nightly tier adds lines of 20 MB and servers configured other ways.
  - **A coverage checklist.** `tests/harness/checklist.py` reads from the code everything
    the suite must test: every tool, feature switch, pair of a tool and a switch that
    changes it, `MEMVARA_*` variable, hook on each host, documented invariant, silent
    failure mode and open bug. A test declares what it covers with
    `@pytest.mark.covers(...)`. `tests/harness/checklist_baseline.txt` lists today's gaps,
    and the fast tier fails whenever the baseline and today's gaps differ, for example
    when a tool is added with no test. A change can still add a line to the baseline, so
    review, not a test, keeps the baseline from growing. The baseline is empty: every
    item on the checklist has a test that covers it, apart from four rules for people and
    two switches that only the plugin repositories act on, which are exempt with a reason.
  - **A model that misbehaves.** `tests/adversarial/model_faults/` drives the write and
    read paths with a scripted model that answers badly: malformed or cut-off output,
    invented predicates, thousands of claims in one reply, timeouts, rate limits, a
    proposal to retire or erase a stored claim, and a tool loop that never stops. Every
    turn must still be stored, nothing may be retired or erased on the model's word
    alone, a read stage that fails must serve the read a store with no model serves, and
    each operation must make the number of model calls `docs/INTERNALS.md` states.
  - **A nightly run.** `scripts/nightly/run.py` runs the slow tiers once a night in a clean
    worktree of `main`, with a time limit on every step, and writes a report that says
    what ran, what broke and what is new. It gives each break a fingerprint, so a break
    seen again is not reported as new. A new break whose severity a step declared gets
    one issue in the private repository memvara/build-health, or a private security
    advisory in this repository when its class is security. Issues go to
    memvara/build-health because every issue in this public repository is public. The
    draft pull request that pins the break is opened here, and it cites the issue as
    `memvara/build-health#<number>`. An
    unclassified break waits for the scheduled session that follows the run, which
    classifies it. A watchdog started by launchd writes a "did not run" report when a
    night is missed. Nothing in the run merges anything.
  - **Hook conformance.** `tests/adversarial/hooks/` runs every plugin hook the way each
    of the five hosts runs it, with the payload that host sends, and checks the reply
    envelope the host reads, where the hooks find the store, the five outcomes of session
    start and recall, deduplication, the recall daemon, the generated registration, the
    time limits, the approve list, and capture's log. Every hook must exit 0 and answer
    within its limit on hostile payloads: empty or invalid input, 8 MB, and nesting
    100,000 levels deep. Twelve bugs it found are pinned as strict expected failures,
    #337 to #348.
  - **Parity across surfaces.** `tests/adversarial/parity/` runs one program through
    `Memvara`, `AsyncMemvara`, `RemoteMemvara` and `AsyncRemoteMemvara`, and one session
    of tool calls through the in-process MCP server and the stdio server in local and in
    cloud mode, and compares every answer exactly. It sets aside only random ids, clock
    readings and the order of ids, and every difference a surface is allowed has a test of
    its own that names where the code documents it. Three differences that nothing
    documents are pinned as strict expected failures: #334, #335 and #336.
  - **A soak and a timing run.** `bench/soak.py` drives a store through thousands of
    seeded turns and has one detector for each failure that raises no error, the ones
    `memvara/telemetry.py` lists, such as a restatement that refreshes nothing or
    redaction that stops matching. One more detector checks that the store's current
    city and employer for the user are the ones the user last named. It runs 10,000
    turns nightly and 100,000 weekly. `bench/perf_budget.py` times `search`, `recall`,
    `remember` and the two hooks that read the store, at 1,000, 10,000 and 100,000
    claims. It records the machine it ran on, and a run made on battery, under load, or
    where the load cannot be read is reported as invalid rather than as a failure. The
    hooks' time limits apply from the first run. The library budgets are set from 14
    valid nights by a rule fixed before any number was measured. The nightly run starts
    the timing run and the 10,000-turn soak as steps of their own, each with its own time
    limit and never rerun, and keeps their records in `local/nightly/records/`, outside
    the night's worktree, so each night is judged against the earlier ones. A timing run
    on battery or under load is reported as invalid. The soak found two bugs: #332 is
    pinned as a strict expected failure, and #333 is fixed (see "Fixed").
  - **Security properties.** `tests/adversarial/security/` checks the places where a
    defect would be a vulnerability. Stored text that imitates a result row or a header
    comes back harmless through every read tool and both hooks that read the store. Two
    servers bound to sibling scopes on one store file answer an id from the other scope
    exactly as they answer an id that never existed. The URL fetcher refuses every private
    address class, including spellings and redirects that hide one. A tampered or
    truncated vector record and a wrong key are detected rather than served. The redactor
    sees every field before it is stored, confirmation tokens cannot be forged, replayed or
    carried to another scope, secrets never reach standard error, argv or `memory_stats`,
    and the vector file, the key file and the daemon socket are owner-only on POSIX.
  - **Scripted sessions and the tool surface.** `tests/adversarial/sessions/` checks the
    MCP server's tool list, input schemas, refusals and one minimal call to each tool under
    every combination of the eleven settings that shape them: in process for all 2,048
    combinations, and over the real pipe for a 12-run orthogonal array in the fast tier, a
    covering array of every three settings nightly, and all 2,048 weekly. Ten more
    scripted scenarios cover recall on every prompt, the three ways to close a fact, time
    travel, documents, confirmation tokens, the graph tools, the profile at session start,
    and expiry switched off beside a read-only server. One bug it found is pinned as a
    strict expected failure: #353.
  - **Framework adapters against the real packages.** `tests/adversarial/frameworks/`
    runs the LangChain, LlamaIndex, CrewAI and LangGraph adapters and the mem0 shim and
    importer in the nightly tier, each against the real framework at the oldest release
    memvara declares it supports and at the newest release. Every framework and release
    gets a virtual environment of its own under `~/.cache/memvara-adversarial/`, reused
    from night to night while nothing it is built from changes, with this checkout's
    memvara reinstalled on every run. A probe inside each environment blocks and records
    any network access, so a framework that reaches the network fails the run. Seven bugs
    it found are pinned as strict expected failures, B80 to B86, filed as #359 to #365.
    Among them are a mem0 shim that refuses the `user_id` a mem0 `add()` call passes, an
    importer that dates mem0's updates at the memory's creation, and a CrewAI floor at
    which nothing can be saved.
  - **Hypothesis** joins the `dev` extra, and CI type-checks `tests/harness`,
    `bench/soak.py` and `bench/perf_budget.py`.
- **`Store.unended_claims`, `store.unended_predicate()` and `Claim.is_unended()`.**
  `forget()` closes every value in a slot that the store believes and that has not ended
  (#282), and it now asks the store for those values instead of reading every value the
  slot has ever held and choosing in Python. `unended_predicate()` is the SQL for that
  population, with the clock behind each marker, built from the same clauses as
  `state_predicate()`. `Store.unended_claims` runs it inside the slot lookup, in
  `slot_history`'s order, and `Claim.is_unended()` is the same test in Python, which
  `Claim.is_live()` now calls after its own valid-time check. On an in-memory store with
  one slot of 501 values, the lookup took 102 µs where reading the slot whole and
  filtering took 7.3 ms (best of 200 runs on a laptop). The method is optional and listed
  in `OMITTABLE`: a store without it keeps working and closes the same values, reading the
  slot whole. `docs/UPGRADING.md` says what the new member does to `isinstance(x, Store)`.
- **`Scope.visible(items)`** returns the items whose `scope` a reader at that scope can
  see, deciding `Scope.sees` once per distinct scope. `why()` uses it on a claim's source
  turns, which keeps `why()` on a claim citing 365 turns at 1.7 ms instead of the 6.1 ms a
  per-turn check cost.

### Fixed

- **Capture logs a line on every path where it decides to do nothing.** It returned
  without a line when a hook had triggered the Stop, when the payload named no
  transcript, when the transcript path named no file, when the transcript's size could
  not be read, and when the transcript had not grown since the last capture. Capture's
  output never reaches the person, so `~/.memvara/.hooks/capture.log` is its only
  account, and on those paths there was no trace that it had run. Each now logs a
  `skipped=` line saying why. #342 (B60).
- **The plugin captures what is said in a headless Claude Code session.** Capture was
  registered on Claude Code as an async Stop hook, so that a 12 to 14 second extraction
  never held a turn open. `claude -p` cancels an async hook when the process exits, so a
  script, a CI job or a scheduled task that ran Claude Code headless stored nothing, and
  nothing said so. Measured on Claude Code 2.1.281, the Stop hook reported the outcome
  "cancelled". Capture on Claude Code is now registered as an ordinary hook that hands its
  work to a process in a session of its own and returns at once, as it already did on
  Codex, Copilot and Cursor. Measured the same way, the hook reported "success" and the
  capture finished after `claude -p` had exited. A plugin repository picks this up when it
  generates `hooks.json` again, which drops `"async": true` from the capture command.
  #398 (B87).
- **A capture payload that is not valid UTF-8 is no longer lost when capture detaches.**
  `run.py` decoded the payload before handing it to the capture child and encoded it
  again, and a byte that is not UTF-8, read the way Python's UTF-8 mode and the C locale
  read it, made the encoding fail. The child was never started, and the turn was lost with
  only a `detach-payload: UnicodeEncodeError` line in `hooks.log`. This affected Codex,
  Copilot and Cursor, and would have affected Claude Code with the fix above. The payload
  is now handed on as the bytes that were read.
- **`docs/API.md` names every method that only one client has.** Its section on a hosted
  deployment did not mention `end()`, `health()` or `whoami()`, which only the hosted client
  has, or `bind()` and `merge_predicate()`, which only the local client has. A caller who
  swapped one client for the other had no warning which calls to guard. The section now
  describes each. It says how the local client ends a fact (`delete(..., close="ended")`
  and `forget(..., close="ended")`), and how to narrow a hosted scoped view, which has no
  `bind()`: `view.memvara.scope(...)`. The parity test that pinned this as an expected
  failure now passes. #336 (B54).
- **The recall hook has a floor for each route, and the hosted route's is 0.35, so it
  stops injecting memories into most prompts a hosted store cannot answer.** Both routes
  used 0.29, measured on the plugin-recall benchmark's seeded store with the hashing
  embedder. The hosted service embeds with `all-MiniLM-L6-v2`, whose scores run higher:
  on a real hosted store of 2,407 claims, six of eight questions the store could not
  answer scored above 0.29 and got memories injected. The hook now applies
  `HOSTED_MIN_SCORE = 0.35` when it reads the hosted service through its own client,
  directly or through the daemon that serves that client, which silences all eight. It
  keeps `MIN_SCORE = 0.29` when it reads a store through the library. One floor could not serve both: on the hashing embedder a scripted session's
  correct answer scores 0.2997, which 0.35 would drop. `MEMVARA_RECALL_MIN_SCORE` still
  overrides both. `lib.fast.recall` takes the new `hosted_min_score` argument, and
  `bench/hosted.py` uses the floor of the route it measures. `docs/BENCHMARKS.md` has the
  measurements. The floor follows the route rather than the store's embedder, so a local
  store on `BAAI/bge-small-en-v1.5`, on which 0.29 filters nothing, or on
  `all-MiniLM-L6-v2`, still gets 0.29; #400 tracks choosing it from the embedder. The seven plugin repositories pick the change up at their next sync.
  #154.
- **One prompt starts at most one recall daemon, and a daemon that loses the race cannot
  strand the winner.** When no daemon was running and a prompt's first read found nothing
  fresh, the recall hook read a second time, wider, and each read started a daemon. The
  widening read no longer starts one. When two daemons did start together, the one that
  bound the socket first listened only after sweeping the other sockets in its folder, so
  the other could take its refused probe for a dead owner, remove its socket file and
  bind its own. The first daemon then kept the store open for its 30-minute idle timeout
  on a socket nothing could reach. A daemon now listens as soon as it binds, and on exit
  removes the socket file only if the path still names its own socket. The fix is in
  `plugin/hooks/daemon.py` and `plugin/hooks/recall.py`; the seven plugin repositories
  pick it up at their next sync. #344.
- **A fact restated many times no longer outranks the fact a query asks about.** Each
  restatement raises a claim's salience, up to a cap of 5.0, and the ranking score used
  the full value. At the cap, the restated claim's quality factor was 1.27 instead of at
  most 1.0, so it ranked above any claim whose evidence for the query was less than about
  21% stronger. For example, "tell me where Galphitor lives" returned "Galphitor likes
  orixtor", restated 200 times, above "Galphitor lives in Viquinix". In the 100,000-turn
  soak, the right claim ranked first in only 11,019 of 13,852 probes. The quality factor
  in the ranking score (`Result.score`) now stops at 1.0, so recency, confidence and
  salience can lower a result from its evidence but never lift it above. Salience above
  1.0 still makes up for freshness or confidence a claim has lost, so among claims that
  match a query equally well, the one restated more often still ranks higher. On a
  30,000-turn soak the right claim now ranks first in 4,183 of 4,183 probes, and
  restated facts still rank higher (correlation +0.81, against +0.86 before). Scores of
  claims whose factor was already at most 1.0 do not change. `Explanation.raw_score`
  still uses the full salience, and the `retrieval.quality_factor` telemetry series now
  reports the factor the ranking used, so it no longer goes above 1.0. #333.
- **The hosted client's `recall()` takes `valid_at`.** `RemoteMemvara.recall(valid_at=...)`
  and `AsyncRemoteMemvara.recall(valid_at=...)` raised `ValueError`, saying that
  `POST /v1/recall` has no time axis. The route takes `valid_at` now, the world clock alone,
  so both clients send it, and `memory_recall` with `valid_at` works in cloud mode. A
  deployment from before the field refuses a dated read with a 422 rather than answering it
  with the present. `docs/UPGRADING.md` has the details. #298.
- **`search()` and `recall()` refuse a memory type that does not exist.** A misspelled name
  in `memory_types`, such as `"procedurel"`, kept no claim, so the call returned nothing
  and raised no error, which a caller could not tell from a store with nothing relevant.
  Both now raise `ValueError: memory_type must be one of episodic, semantic, procedural,
  not 'procedurel'` before reading anything, the words `remember()` uses (#288). The check
  is in `HybridRetriever.search`, so the async classes refuse too, and the hosted clients
  refuse before sending the request rather than leaving it to the server's 422. #289.
- **A ranked read whose model call fails now serves the plain read.** On a retriever with
  a `read_selector`, `search(ranked=True)` gathers up to `rerank_top_n` turns for the
  selector. When the selector failed (outcome `fallback`, `key_rejected` or `disabled`),
  that larger pool was still interleaved with the claims, so the read returned more turns
  than a plain read takes, and they pushed out facts the plain read shows. For example, a
  read that took 3 turns returned 8 and lost the fact "user lives in Berlin" from its
  `recall()` block. Every outcome but `applied` now returns exactly the plain read, as
  `docs/INTERNALS.md` already said. `disabled` still spends nothing on the cross-encoder,
  so it skips the plain read's reranker pass. A rewritten read follows the same rule for
  its reranker pass over the fused list. A failed ranked read now costs one more local
  retrieval, from the query vector it already has. On `fallback` or `key_rejected`, where
  plain reads use a reranker, it also costs the plain read's reranker pass, after the one
  the ranked stage spent ordering the turns for the selector. #308.
- **One claim with an unreadable confidence no longer costs the whole batch.** When a
  model's answer gave one claim a confidence written as an integer of a few hundred
  digits, the shared shaping in `memvara/llm/_shape.py` raised `OverflowError` while
  reading it. The write path catches errors around the whole extraction call, so every
  claim in that batch was lost and the batch was marked deferred. The confidence is now
  read as unknown (0.5), the way a NaN or a word already was, and the other claims are
  stored. #304.
- **The MCP server refuses a store from a newer version in one line.** Started on a store
  written by a newer version of memvara, `memvara-mcp` and `python -m memvara.server`
  exited with status 1 and a full Python traceback. The store's refusal was already clear;
  the command line caught the configuration and embedder errors but not this one. It now
  exits with status 2 and one `memvara-mcp:` line carrying the store's message, as it does
  for an embedder mismatch. Any other error at startup still ends in a traceback. #299.
- **Session start says so when the store did not answer, instead of "nothing stored
  yet".** Session start swallowed each section's failure: the scope line, the standing
  block and the notes each became empty, and with every section empty it reported
  "nothing stored yet", a claim about the store's contents it had no basis for, and
  logged nothing. On a host that shows no status line, an unreachable store looked
  exactly like no store configured. Session start now keeps each section that failed,
  logs `failed section=<section> reason=<exception class>` to `session_start.log` on
  every host, and reports "recall failed" when nothing arrived because a section failed.
  When some sections arrived and one did not, the status line names it, as in "session
  opened with 3 memories · notes unavailable". "Nothing stored yet" now means every
  section answered and was empty. #339.
- **The standing preferences are injected once when a session opens.** Session start
  injects them, and the recall hook checks them again every 15 minutes, injecting them
  only when their digest changed. Session start recorded no digest, so the first prompt
  of every session found the check due and the digest different, and injected the whole
  block a second time, with the status "standing preferences updated" although nothing
  had changed. Session start now records the digest and the time of the block it
  injected in the session's recall state, and recall computes the digest the same way,
  so the first prompt finds the block unchanged. #343.
- **Session start and recall answer within their time limits when the hosted store does
  not answer.** The hosted client waits up to 6 seconds for each request and retries a
  request that got no answer once, and a hook makes several calls, so against an endpoint
  that accepted connections and never answered, session start ran about 60 seconds and
  recall about 36. The host stops a hook at its limit, 20 seconds for session start and
  10 for recall, so the turn got no memories and no status line. Both hooks now set one
  deadline for the whole hook, 1.5 seconds before their host's limit, and every hosted
  call, and recall's wait for its daemon, waits at most the time left and is not started
  or retried once it has passed. The hooks then report that the store did not answer, as
  they do for any other failed call. The daemon and the capture hook set no deadline and
  are unchanged. #345.
- **A configured local store that cannot open is reported as a failure, not as "not
  configured".** When `MEMVARA_DB` named a store that exists and fails to open, such as a
  file that is not a SQLite database, session start and recall reported "not configured",
  exactly as they do when no store is configured, and wrote no log line, so a person
  could not tell a broken store from a missing one. Both hooks now report "recall failed"
  where the host shows a status line, and log `failed reason=open:<exception class>`, in
  `recall.log` and in `session_start.log`. When the machine also has a hosted login, the
  hooks still read from the hosted store, as before. #337.
- **Recall answers a prompt of any size within its limit.** The recall hook sent the whole
  prompt to the store as its query, and the store's time grows with the query, about 2
  to 3 seconds a megabyte on a laptop. So a pasted log file of about 4 MB or more ran
  past the 10-second limit every host gives recall, and the turn got no memories and no
  status line. The hook now reads at most 8,000 characters of a prompt: a longer one
  keeps its first and last 4,000, where a question usually is. A 16 MB prompt is now
  answered in under a second. #348.
- **`import_mem0` dates mem0's updates and deletes when they happened.** mem0 writes an
  UPDATE or DELETE row with its memory's creation time in `created_at` and the time of
  the event in `updated_at`, and the importer read `created_at`. So every imported update
  ended the old value on the day the memory was created, and every delete stopped belief
  on that day too. The importer also sorted the rows by that date, so rows with the same
  date were replayed in the order of mem0's random row ids, and an update or delete
  replayed before its ADD left the wrong value live, or brought a deleted memory back.
  The importer now dates an UPDATE or DELETE by `updated_at`, falling back to
  `created_at` when the column is missing or empty, and replays events in the order they
  happened, with an ADD first when two share an instant. `HistoryRow.updated_at` is now
  a `datetime`, as its type always said, and `HistoryRow.at` gives the time of the
  event. #365.
- **Recall answers a prompt that holds half of a surrogate pair.** A client written in
  JavaScript can send one, an emoji cut in two, which `JSON.stringify` escapes as
  `\ud83d`. Python decodes it into a string that cannot be encoded, the store hashes each
  query with `text.encode()`, and the recall hook reported the whole recall as failed
  although the store was healthy. The hook now drops the half character from the prompt
  before it searches. #347.
- **The LlamaIndex retriever's docstring shows an example that runs.** It showed
  `index_or_engine.as_query_engine(retriever=MemvaraRetriever(mem, user="alice"))`, which
  raises `TypeError` in llama-index-core at both memvara's floor, 0.13.0, and 0.14.25:
  `as_query_engine` builds a retriever of its own and passes its keyword arguments on as
  well, so `retriever` arrives twice. The docstring now shows
  `RetrieverQueryEngine.from_args(MemvaraRetriever(mem, user="alice"))` and says why
  `as_query_engine` does not work. #362.
- **The MCP server refuses NaN for a number argument.** The server's JSON parser accepts
  the bare token `NaN`, and the validator let it through the bounds on `confidence` and
  `min_score`, because every comparison with NaN is false. A NaN `min_score` then acted as
  no floor at all. The validator now refuses NaN for every number argument, with
  `<tool>.<argument> must be a number, got NaN`, before anything is read or written.
  #312.
- **A metadata filter key that ends in a newline is refused.** The key pattern
  `^[A-Za-z0-9_.-]{1,64}$` was checked with Python's `re.search`, where `$` also matches
  just before a newline at the end of the value, so `memory_search` and `memory_recall`
  accepted the filter key `"team\n"`. The validator now matches a pattern against the
  whole value, which is what `$` means in a JSON Schema pattern. #314.
- **A lone surrogate in the key of an object argument is refused.** The validator checked
  a key only when the argument's schema declared a pattern for its keys, and
  `memory_add_document.metadata` declares none, so a metadata key holding half of a
  character, such as `"a\ud800b"`, was stored. Every key of every object argument is now
  checked like a string argument, and a lone surrogate in one is refused with the same
  "unpaired surrogate" message a string value gets. #315.
- **The command-line help names everything the command line and the server's
  configuration accept.** `memvara --help` and `memvara-mcp --help` now name `--version`.
  The server's help now lists `'openai'` among the `MEMVARA_LLM` backends, describes all
  22 feature switches instead of 12, and describes the twelve variables it left out:
  `MEMVARA_SERVER_URL`, `MEMVARA_LLM_MODEL`, `MEMVARA_LLM_MAX_CLAIMS`,
  `MEMVARA_LLM_MAX_TOKENS`, `MEMVARA_LLM_TIMEOUT`, `MEMVARA_LLM_EXTRA_BODY`,
  `MEMVARA_LLM_EXTRACT_SYSTEM`, `MEMVARA_LLM_TERSE_CLAIMS`, `MEMVARA_EXTRACT_GUIDANCE`,
  `MEMVARA_ADVISE_REPLACEMENTS`, `MEMVARA_CLOSED_VOCABULARY` and
  `MEMVARA_NAT64_PREFIXES`. New tests fail when the help leaves out a variable the
  configuration reads, a feature, or a model backend. #297.
- **The stdio MCP server reads UTF-8, whatever the locale says.** The server read its
  requests in the locale's encoding, but the MCP stdio transport is UTF-8. Under a strict
  UTF-8 locale, one byte that was not UTF-8 ended the server, so the agent had no memory
  for the rest of its session. Under another encoding, such as cp1252 on a Windows pipe,
  UTF-8 text was decoded wrongly, so "Zürich" was stored as "ZÃ¼rich". The server now
  reads standard input as UTF-8. A line with a byte that is not UTF-8 gets a JSON-RPC
  parse error (`-32700`) that points at the first such byte, and the server carries on.
  Standard error, where the server writes its startup refusals, is now written as UTF-8
  too, and so is standard output, where `--help` prints a usage that holds em dashes.
  #311.
- **A claim that matches a search is never returned behind claims that do not.**
  `search()` caps each fact slot (the same owner, subject and predicate) at two places in
  the head of the list, and moved the slot's third and later claims to the very end,
  behind results that score 0 and do not match the query at all. So for a user who knows
  C, C# and C++, a search for "C++" returned "C" last, behind eight unrelated facts, and
  in a read with one more candidate "C" fell out of the top 10. The demoted claims now go
  behind the other matching results and ahead of every result that scores 0. The list
  is in score order except for that demotion. LOCOMO retrieval does not move, because it
  scores conversation turns and the cap applies to claims. #327.
- **One request nested too deeply no longer ends the stdio MCP server.** Python's JSON
  decoder raises `RecursionError`, not `ValueError`, on nesting deeper than the
  interpreter's stack allows, and the server let it escape, so a single such line ended
  the agent's memory for the rest of the session. The line is now answered with a JSON-RPC
  parse error (`-32700`, "nested too deeply to parse"), and the server carries on. #268.
- **`memory_standing` and `standing()` refuse a `k` below 1.** With `k=0` the tool replied
  that no standing preferences were stored, in a scope that held some, and
  `Memvara.standing(k=0)` returned an empty list; a caller could not tell either from a
  really empty store. The tool's `k` now has a minimum of 1, like every other tool's `k`,
  and refuses a smaller value with `memory_standing.k must be >= 1`. `standing()` on
  `Memvara`, `RemoteMemvara` and their async twins raises `ValueError` for it, as
  `profile()` already did, and the hosted clients refuse before sending anything. #269.
- **`remember()` takes `memory_type` as a string.** `memory_type="procedural"`, the
  spelling `memory_remember` uses, used to fail with `AttributeError: 'str' object has no
  attribute 'value'` when the claim was stored. `remember()` now accepts a `MemoryType` or
  its value as a string, and refuses any other string with a `ValueError` that names the
  argument, before anything is written. #270.
- **The hosted Python client raises `AuthError` for a bad key, and retries what
  memvara-cloud marks retryable.** memvara-cloud answers a missing or unknown key with 401
  and the code `unauthenticated`, and the client mapped only `unauthorized`, so a bad key
  raised a plain `RemoteError`. The client also read `retryable` beside `code`, where
  memvara-cloud never puts it. The server sends it inside `detail`, for a write still
  running under the same `Idempotency-Key` (409 `conflict`), or not at all, for
  `unavailable` (503), which it documents as retryable. So neither was retried, and a
  retried write whose first attempt was still running raised instead of returning that
  attempt's response. `unauthenticated` now maps to `AuthError`, `retryable` is read from
  `detail` as well, and `unavailable` is a retryable `ServerError`. A bare 503 with no
  envelope is still not retried.
- **A retraction dated in the future no longer stores a tombstone that ends before it
  begins.** The tombstone a retraction writes was closed on the world clock at the
  instant of the write. So a retraction with a future `valid_from`, such as
  `remember(..., polarity=-1, valid_from=<next year>)`, stored a row whose `valid_to` came
  before its `valid_from`, and `history()` and `why()` showed that inverted interval. The
  tombstone's world clock now closes at the write or at the tombstone's own start,
  whichever is later, which is the rule every other closure follows. A future-dated
  tombstone therefore has `valid_to == valid_from`, an empty interval. Its belief clock
  still closes at the write, and the value it retracts still ends at the retraction's
  start. `Reconciler.apply` also reads a naive `now` as UTC, as the rest of the library
  reads an instant built without a time zone, instead of raising `TypeError`. #275.
- **Restating a fact with an earlier start keeps the earlier start.** Writing a value the
  store already held live, with a `valid_from` before the stored claim's, was treated as
  a repeat: the stored claim was reinforced and the earlier start was dropped, so a read
  of the earlier period returned nothing. The write now stores a claim for the earlier
  period, ending where the stored claim begins, and reports it under `added`. That is the
  rule a single-valued slot already applied to a different value that began before the
  live one, and it applies to every predicate. The stored claim is not changed, so a read
  of the past as the store believed it before the write returns what it did. #283.
  - Only stored claims the writer can see are compared: those in its own scope and in
    the broader scopes it reads, never those of a sibling project, agent or session.
  - Restating a period the store already holds, such as the same earlier start a second
    time, reinforces the claim for that period and stores nothing. Restating from an
    even earlier start stores only the part not yet held.
  - A caller's repeat that names `expires_at` is still a repeat, so the expiry lands on
    the claim on record. A model's restatement is stored for its earlier period like
    any other, and its expiry stays on the claim it creates.
  - `memory_remember`'s reply no longer says such a fact stopped being true where the
    stored claim begins; it says the same value is stored from there.
  - **Not covered yet: a turn that `add()` takes for a repeat in tier 0**, before
    extraction and so before the reconciler. A turn that embeds as a near-duplicate of a
    stored claim, or whose text is exactly that of the turn a claim came from, still
    reinforces that claim, and its earlier date is lost. #318 tracks this.
- **`forget()` retires a value stored to begin later, as well as the values in force.**
  It retired only the values in force at the time of the call, so a value stored with a
  future `valid_from` stayed believed, and the forgotten slot answered again when that
  value began. `forget()` now retires every value in the slot that the store believes and
  that has not ended, values stored to begin later included, and returns them with the
  others. A value that has already ended is left as it is. `forget(close="ended")` closes
  the same values, and a value that has not begun by `at` is ended at its own start, so
  it is true at no instant. `memory_forget` and `memory_end` given a `predicate` call
  `forget()`, so they do the same, and their descriptions, argument errors and replies now
  say so in one term, "a value stored to begin later". A server started with
  `MEMVARA_MODE=cloud` does not say it: the hosted deployment runs its own `forget`, which
  does this only once the deployment runs a release with this fix, so there the two tools
  promise every current value and nothing more. `forget_matching()` and its two tools
  are unchanged and still close only what is in force now, because their preview is a
  present-tense search; their docstring and descriptions now say so, and say to close a
  value stored to begin later by its id. #282.
- **`memory_end` no longer says a value it ended before it began is true until then.**
  Ending a value that has not begun yet, by its `claim_id` or as part of its slot, ends
  it at its own start, so it is true at no instant. The reply counted its ending as one
  still in the future: it said the value was true until then, that `memory_recall` kept
  returning it, and that it still answered about the period before its ending. It now
  says the value had not begun when it was ended and is true at no instant. A value
  stored to begin later and ended after its start is true between the two, and the
  reply now says that too, where it used to say `memory_recall` kept returning it;
  `memory_remember`'s reply shares that note.
- **A retraction repeated after the first one's expiry has passed keeps a record of its
  own.** A retraction that repeated an earlier one was folded into the earlier tombstone
  even when that tombstone's `expires_at` had passed. The write reported nothing, and
  when the expiry sweep erased the old tombstone it erased the only record of the new
  retraction with it, so a retraction written with no expiry disappeared. A tombstone
  whose expiry has passed is now left out of that lookup, as an expired claim already is
  when a fact is repeated, so the repeat is handled as a retraction the store has no
  record of. Where nothing else in the slot is live, it writes a tombstone of its own,
  which the sweep leaves in place. #284.
- **Two processes opening a new store at the same moment no longer make one of them fail
  at startup.** The first open of a store switches its file to WAL mode. While another
  connection held the file's write lock, SQLite refused that switch at once instead of
  waiting, so one of the processes failed within a few milliseconds with
  `sqlite3.OperationalError: database is locked`, where every other write waits for up to
  five seconds. This happened on the first run after the plugin was installed, when the MCP
  server and the plugin's hooks open the new store together, and when two agent sessions
  started at once; when the server was the one that failed, the agent had no memory tools
  for that session. Now one store at a time runs the schema and the migrations, so a store
  that opens while another is creating or upgrading the file waits for it, for up to ten
  minutes, and then opens the finished store. The wait is long because an upgrade can be:
  one took 26.6 seconds for 300,000 claims. Ctrl-C ends it within about a quarter of a
  second. Only an open that creates or upgrades the store takes this lock. The open of a
  store this version has already finished with does not, so established stores never wait
  for one another. An open that creates or upgrades a store must be able to write
  `<db>.lock`: if the file exists and this user may not write it, the open raises
  `PermissionError`, naming the file and the fix. An open of an established store needs
  only to read the file, as before, and neither kind needs permission to add a file to the
  store's directory. The switch to WAL mode is also tried again for up to five seconds, for
  a connection from outside memvara that holds the write lock. #281.
- **`clear_embeddings()`, and so `reembed()`, refuse when this process may not write
  `<db>.lock`.** A clear takes that file exclusively to make sure no other store has the
  database open, because clearing truncates the vector file they map, and a process that
  still maps it crashes on its next vector search. SQLite opens a file this process may not
  write read-only, and there the exclusive lock silently became a shared one. So with a
  read-only lock file, such as one another account created, the clear went ahead while
  another process had the store open, and that process then died with SIGBUS. The clear
  now raises `PermissionError`, naming the lock file, and changes nothing. #350.
- **`clear_embeddings()`, and so `reembed()`, work in a directory where the account may not
  add files.** A clear asks for `<db>.lock` exclusively, and on that empty file SQLite
  needed a new `<db>.lock-journal` to do so. In such a directory every clear failed, and
  the failure was reported as `StoreInUseError`, with advice to stop other processes that
  did not exist. The lock file's connection now keeps its journal in memory, and a clear
  reports `StoreInUseError` only when another store really holds the file; any other error
  is raised as itself. #324.
- **A `reembed()` that refuses now changes nothing.** It gave the `Memvara` and its writer,
  reader and consolidator the new embedder before the clear could refuse with
  `StoreInUseError` or `PermissionError`. So after a refusal the object held the new
  embedder beside the old vectors, although the refusal said nothing had changed, and with
  an embedder of the same width every search compared two unrelated vector spaces without
  an error. The clear now runs first, so a refusal leaves the old embedder everywhere.
  #324.
- **The store's erasure methods read what they erase under the write lock.**
  `SQLiteStore.erase_claim`, `erase_episodes` and `purge` each read what to erase before
  their first write, outside the write lock. Two `erase_claim` calls on one claim at once,
  from two handles or two processes, could both find the row, and the second wrote an
  erasure record, and reported the claim erased, although it had erased nothing.
  `erase_episodes` could erase a turn that a claim had come to cite in the meantime, so
  that claim's provenance pointed at nothing. `purge` listed the vectors it blanks and
  counts before it took the lock, so a claim written in between lost its row while its
  vector was left out of both. Each now runs in one `batch()`, which holds the lock from
  before its first read.
- **A mem0 import no longer brings back a claim another writer erased during it.** The
  importer keeps the claim each memory's previous event wrote, and an UPDATE event
  retires that claim by writing the importer's copy back. If another handle or process
  ended, retired or erased the claim between the two events, the import undid that
  change; an erased claim came back, text included, beside its own erasure record.
  `write_note` now reads the claim again under the write lock, closes the stored row, and
  retires nothing when the claim is gone or no longer live.
- **Deleting a document erases the chunks a new version stored while it waited.**
  `delete_document()` listed the document's chunks before its transaction and erased only
  those. The chunks an `update_document()` from another handle or process stored in
  between stayed on disk, text and all, belonging to no document, after the delete had
  reported success. The delete now reads the document and its chunk list inside its
  transaction, under the write lock.

### Security

- **A repeated value no longer reinforces a claim in a scope its writer cannot see.**
  Writing a fact the store already holds reinforces the claim on record, and the lookup
  that finds that claim matched on owner (tenant and user) only. So a fact remembered in
  project A, when project B already held it, reinforced B's claim: nothing was stored in
  A, A's reads returned nothing, and the receipt reported the fact as already known. The
  same happened between two sessions or two agents of one project, and from the user's own
  level into a project. A repeat now reinforces only a claim in the writer's own scope or
  a broader one it reads, and is otherwise stored as its own claim in its own scope. A
  retraction that repeats one already recorded, and a word-for-word repeat of a turn,
  follow the same rule. GHSA-xcp9-68f5-6g9q.
- **`why()` and `memory_why` list only the source turns and superseded claims the caller
  can see.** A claim can cite turns from several scopes: a user-level preference restated
  in two projects cites a turn from each. `why()` returned all of them, so one project
  could read another project's turn text through a claim they both see. Turns and
  superseded claims from a scope the caller cannot see, such as another project or a
  sibling session, are now left out. This also covers claims that absorbed a write before
  the first fix. GHSA-xcp9-68f5-6g9q.
- **A write in one session or agent no longer closes a value a sibling session or agent
  holds.** The claims competing for a slot include every session and agent of the project.
  A new value or a retraction in session s2 ended the value session s1 held, which s2
  cannot read, and returned it in s2's receipt, so `memory_remember` showed s2 the ended
  value. A supersession or retraction now closes only claims in the writer's own scope, a
  broader scope it reads, or a narrower scope beneath it. A user-level write still ends a
  value a session holds. GHSA-xcp9-68f5-6g9q.
- **A claim can cite only turns its writer can see.** `remember(sources=[...])`,
  `supersede()` and the `memory_remember` tool's `sources` argument took any turn id and
  stored it. Ids are not secret, so a caller could make a claim cite another scope's turn,
  which `erase(sources=True)` could then reach. An id of a turn in a scope the claim
  cannot see, or of no turn at all, is now left out without an error, so the claim
  returned does not tell the caller which ids exist. A new `Episode` passed in `sources`
  is stored as before. GHSA-xcp9-68f5-6g9q.
- **A turn counts as extracted only when its own scope can see a claim citing it.**
  `pending_extraction()` and `reextract()` treated a turn as done when any claim in the
  tenant cited it, including one in another project that had absorbed the write. Such a
  turn is now pending again, so an extraction worker reads it and stores the fact in the
  turn's own scope. GHSA-xcp9-68f5-6g9q.
- **The plugin's approve hook approves only the tools of the server named `memvara`.** The
  hook answers "allow" for memvara's read-only memory tools, so the agent host skips its
  permission prompt. It matched a tool by the last segment of its name, such as
  `memory_recall`, and never checked the server. Claude Code, Codex, Copilot and Cursor
  run the hook for any tool name that contains `memvara`, so there a tool named
  `memory_recall` on any MCP server whose name contains `memvara` ran without a prompt.
  OpenCode's shim asks the hook about every permission request, so there any server's tool
  whose name ended in `__memory_recall` did. Each host now lists the exact prefixes of the
  server keyed `memvara`, which every installer writes, and a tool is approved only when
  its whole name is one of them followed by a read-only tool's name. A server renamed from
  `memvara` is asked about on every read. The hook sees only the server's key, so a
  different server configured under the key `memvara` itself is still approved;
  `SECURITY.md` lists that as a known limitation. GHSA-69rp-jj7j-cgh4.
- **Two writers on one store no longer both fill a single-valued slot.** A write looked up
  the slot before it held the database's write lock, because Python's `sqlite3` module
  begins a transaction only at the first write statement. Two handles on one file, such as
  the MCP server and the hooks' daemon, could each find the slot empty and each add a
  value, and both values stayed live, with neither ending where the other began. Two
  writes of the same value could store it twice in the same way, instead of reinforcing
  one claim. `SQLiteStore.batch()`, in which `remember()` and `add()` look up the slot,
  now begins with `BEGIN IMMEDIATE`, so a write holds the lock from before its first
  lookup. A second writer waits until the first commits, then finds its value and ends it,
  or reinforces it when the value is the same. A writer that waits longer than SQLite's
  five-second busy timeout still gets `database is locked`, now before its batch has run.
  `docs/UPGRADING.md` says who else this changes. GHSA-pmx8-j968-wpqw.
- **A write that waited for another writer is no longer believed from before its wait.**
  `remember()` given no `recorded_at` recorded the claim at the instant it was called, but
  retired whatever the claim displaced at the instant it ran, after it had taken the write
  lock. With `close="retired"`, the old value's belief ended at the later instant and the
  new value's began at the earlier one, so a read of the past between the two returned
  both values. The gap was microseconds for a write that took the lock at once, and as
  long as the wait for one that waited, up to SQLite's five-second busy timeout. The
  default `recorded_at` is now the instant the write takes the lock, which is also the
  instant it retires what it displaces, so the old value's belief ends exactly where the
  new one's begins. `remember(replaces=...)` does the same. A write given neither
  `recorded_at` nor `valid_from` also begins at that instant, so its two instants still
  come from one reading and whatever it ends stops exactly where it starts; with a
  `valid_to` and no `valid_from`, it still begins at the instant of the call. A
  `recorded_at` the caller passes is stored as it is. `remember()` refuses an `expires_at`
  that is not in the future, and it now checks it again at the instant the write takes the
  lock: a write that waited until after its expiry was stored already expired, and the
  next sweep erased it. Such a write now raises the same `ValueError` and writes nothing.
  `docs/UPGRADING.md` says who can notice the difference. GHSA-w7cf-jc6v-fq6h.
- **`delete()` no longer undoes another writer's ending or brings back an erased claim.**
  `delete()` read the claim, and then wrote the whole row back later, outside any
  transaction. If another writer ended the claim in between, for example with a new value
  that superseded it, the copy `delete()` had read overwrote the ending, so the claim was
  retired with no end and no pointer to the value that replaced it. If `erase()` removed
  the claim in between, `erase()` reported success, and the delete then wrote the claim
  back, its text included, beside its own erasure record. `delete()` now reads and writes
  the claim in one transaction that holds the database's write lock from before the read,
  so an ending made in the meantime is kept, and a claim erased in the meantime stays
  erased and `delete()` returns `False`. The other methods that read a claim before they
  write it now do the same. `forget()` and `forget_matching()` close the claims as they
  stand once the lock is held, and `forget_matching()` refuses a claim closed in the
  meantime. `supersede()` and `remember(replaces=...)` refuse a claim closed in the
  meantime, `link()` refuses a claim erased in the meantime, a second `erase()` of one
  claim returns `False` and records nothing, and the expiry sweep leaves a claim whose
  expiry was moved in the meantime. GHSA-vgpm-hrr4-g649.
- **A consolidation pass no longer undoes a write made while it ran.** `consolidate()`
  reads a snapshot of the live claims, decides what to change, and wrote the changed
  claims back whole. A claim that another handle or process ended, retired or erased
  between the snapshot and the write was written back as the snapshot held it: the ending
  was undone, so two values of one slot were live, and an erased claim came back, text
  included, beside its own erasure record. The pass now reads each row again inside the
  transaction that writes it, under the write lock, and writes it only if it is still
  exactly as the snapshot read it. A row that changed is left as the other writer left it,
  and the next pass decides about it again. The two rows one merge changes are written
  together or not at all. The counts `consolidate()` returns are still what each stage
  decided, and the `consolidate.rows_written` metric counts only the rows written.
  GHSA-xw5r-jx55-x5px.
- **`add()` of a repeated turn no longer undoes a write made while it ran.** When a turn
  repeats one already stored, or restates a stored claim closely enough, `add()` reads the
  claims it restates and reinforces them later, in the transaction that follows
  extraction, which can include a model call. The reinforcement wrote the copy read
  earlier back whole, so a claim that another handle or process ended, retired or erased
  in between had that change undone; an erased claim came back, text included, beside its
  own erasure record. The reinforcement now reads each claim again under the write lock
  and leaves alone a claim that is gone or no longer live. GHSA-c96v-h8jv-9jj4.
- **The identity and predicate repairs no longer undo a write made while they ran.**
  `backfill_entities()`, `backfill_predicates()` (which `merge_predicate()` runs) and
  `split_entity()` read the claims they may change, decide, and wrote the changed claims
  back whole. A claim that another handle or process ended, retired or erased in between
  was written back as the pass had read it, so the other writer's change was undone; an
  erased claim came back, text included, beside its own erasure record. Each pass now
  reads its rows again inside the transaction that writes them, under the write lock, and
  writes a slot's claims only if every one of them is still exactly as the pass read it. A
  slot another writer changed is left as that writer left it, and running the pass again
  applies it. `RekeyReport.written` and `MergeReport.written` count only the rows written,
  and `SplitReport` has a new `written` count that does the same. GHSA-cvvf-2vpp-cv9w.
- **A document deleted while it was being extracted or updated no longer comes back.**
  `add_document()` and `update_document()` store a document's chunks and then index and
  extract them outside any transaction, which can include a model call. Each status after
  that was recorded by writing back the whole document as it had been read before. A
  document that another handle or process deleted in between came back, title and path
  included, after its delete had reported erasing it, and a title, path or metadata
  another writer set in between was undone. `update_document()` also wrote back the
  document it had read before reading new content, so a document deleted in between came
  back, with the new chunks. Each status is now written onto the row as the store holds
  it, under the write lock, and only while the row still holds the content the status
  describes, and a document deleted before its extraction begins is not read.
  `update_document()` reads the document again under the write lock and raises `KeyError`
  for one deleted in the meantime. A re-add that retries unread chunks reads them under
  the write lock as well, so it cannot write back a chunk that a delete erased. When
  another writer stored new content in between, so that a status is not written,
  `add_document()` and `update_document()` return the document as the store holds it,
  rather than their own copy with a status and a chunk count that were never stored.
  GHSA-3324-rp58-x533.
- **A turn erased while it was being read no longer leaves facts behind.** `add()` and
  the extraction of a document's chunks write the claims they read after the model call,
  if there is one. A `purge()` or a `delete_document()` from another handle or process
  that erased the turn in between did not stop them: the claims were written anyway,
  citing a turn that no longer existed, so facts read from the erased text outlived the
  erasure that had reported removing it. The claim transaction now reads again, under the
  write lock, which of its turns are still stored. It drops a claim whose every turn is
  gone, and the others cite only the turns still stored. An end that agentic extraction
  proposed from a gone turn is reported as `not_applied`. A turn that restates a stored
  claim reinforces it in the same transaction, and a restatement whose every turn is gone
  is skipped as well, so the claim gains no observation and the receipt does not list it.
  GHSA-pw35-phw9-hwm9.
- **Erasing a vector another process wrote now removes it from the vector file.** A store
  blanked an erased claim's or turn's row in `<db>.vecs` only inside the part of the file
  it had mapped. When another process had written the vector after this store mapped the
  file, or this store held no vector when it opened, `erase()`, `erase_claim()` and
  `purge()` reported success and the vector stayed on disk, where the text can be
  recovered from it. They now open the file if needed and blank a row outside the mapping
  through the file itself. `prove_erased()` certified such an erasure, because it counted
  only database rows. `erase()` now records which row of the vector file the vector held,
  and the proof reads that row from the file itself and reports it as `vector_file`, so
  a vector left on disk makes the proof fail and `erase()` raise `ErasureIncomplete`. The
  new column moves the SQLite store to schema 17. GHSA-p37g-qr47-wjxj.
- **A retired claim is no longer closed again.** `delete()` set a claim's
  `invalidated_at`, the instant the store stopped believing it, again on every call, and
  added another closure record. A second call moved that instant later, so every read of
  the past between the two calls believed the claim again. Ending a retired claim did the
  same from the other clock: `delete(close="ended")`, which is what `memory_end` does for
  one claim, set `valid_to` on a claim `memory_forget` had retired and added a second
  closure record, so `memory_history` showed it as a fact that ended rather than one we
  took back, while the tool replied that nothing had changed. A claim that is already
  retired is now left exactly as it is, whichever closure is asked for: `delete()` writes
  nothing and returns `True`, and a `reason` given to that call is not recorded.
  `close_out`, which every closure goes through, changes neither clock of a retired claim
  and adds no record. `memory_forget` on a retired claim now says it is already retired
  and that nothing changed, instead of "Retired claim", and so it does when another writer
  retired the claim while the call ran, which it tells by reading the claim again after
  its write and comparing the reason on record with its own. A claim whose retirement is
  recorded but dated to take effect later is retired too, so a new value, a retraction,
  `forget()` and `forget_matching()` leave it out of what they close. GHSA-97rw-w92g-4p83.
- **A second value scheduled for a single-valued slot now replaces the first.** A value
  written to begin in the future is believed from the moment it is recorded, but the
  reconciler compared a new value only with the values in force at the time of the
  write. So a second scheduled value did not end the first, and from their start both
  were live, as were any later ones. Every value that is believed, not retired and not
  yet ended now competes, scheduled ones included, by the rules that already applied: one
  that begins earlier ends where the new value begins, one that begins at the same instant
  collapses, and one that begins later ends the new value. A value the write leaves
  unchanged, such as one already ended where the new value begins, is no longer written
  again, named as replaced by the new value, or listed in `receipt.closed`.
  GHSA-rc7c-jpmj-jrfc.
- **A model's expiry can no longer erase a claim the caller asserted.** When a new claim
  repeated one on record and carried an `expires_at`, the reconciler put that expiry on
  the claim on record, whoever proposed it. Model output could therefore erase a caller's
  claim: single-call extraction accepted any instant in its output, one in the past
  included, which hid the claim at once, and an agentic `propose_claim` that repeated a
  stored fact put its expiry on it, so the next sweep after that instant erased it. Only a
  caller's repeat, from `remember()` or an importer, now moves an expiry onto a claim on
  record. A model's repeat reinforces the claim and leaves its expiry as it was, a model's
  expiry is kept only on a claim its own proposal creates, and single-call extraction,
  which is offered no expiry, drops any it returns. GHSA-h9pm-mpg7-8324.
- **The MCP server no longer writes a reply line that is not JSON.** A request whose `id`
  was `NaN`, `Infinity` or `-Infinity`, which are not JSON, or a number too large for a
  double, such as `1e400`, was accepted, and the reply echoed the id as a bare `NaN` or
  `Infinity`. A strict parser such as JavaScript's `JSON.parse` cannot read that line, so
  the client lost the reply or its session. A request whose id is, or holds inside an
  object or array, one of those numbers is now a parse error (-32700), answered with a
  null id, and the server's encoder refuses to write a number JSON cannot carry. A reply
  that holds one anywhere is answered instead with a JSON-RPC internal error (-32603)
  carrying the request's id, the reason is written to standard error, and the server goes
  on serving. The same numbers anywhere else in a request, such as in a tool's arguments,
  are read as before and go to the tool's own argument check, because no reply copies
  them. GHSA-fwrg-wp6q-jcqm.
- **The files the plugin's hooks keep are now readable by your account only.** The hooks
  wrote their logs and state under `~/.memvara/.hooks` with the default modes, which
  under the usual umask are 0755 for a directory and 0644 for a file, so every account
  on the machine could read them. They hold text a person or a model wrote:
  `capture.log` keeps up to 200 characters of a model reply it could not use,
  `recall-sample.log` (when switched on) the first 90 characters of each prompt and 70 of
  each memory recalled for it, and
  `capture-state.json` the path of every transcript the capture hook has mined, beside
  `recall.log`, `hooks.log`, `usage.jsonl` and the lock files. `~/.memvara` itself was
  0755 when a hook, `memvara-mcp login` or `memvara-mcp init` created it. Every directory
  from `~/.memvara` down is now created 0700 and every file 0600, by the Python hooks and
  by the OpenCode plugin's shim, and a hook takes any permission for group and others off
  a directory or file that already has it, the first time it uses it in a process.
  `login` and `init` create the directory 0700, and take any permission for group and
  others off a `~/.memvara` that already has it. GHSA-6vr5-q59v-r6vw.
- **OpenCode transcripts are written privately and removed after capture.** OpenCode
  gives a plugin no transcript, so the OpenCode plugin wrote each session's messages, a
  whole conversation, to `$TMPDIR/memvara-opencode/<session>.jsonl` for the capture hook
  to read, with the default modes and for a day. On Linux `$TMPDIR` is usually the shared
  `/tmp`, so every account on the machine could read the conversation, and another
  account could have made that directory first. The transcript now goes to
  `~/.memvara/.hooks/opencode`, 0600 in a 0700 directory, and is removed when the capture
  reading it is done. A newer transcript is written to a new private file and renamed
  over the old one, so a capture still reading the older transcript keeps reading all of
  it. The plugin removes the transcripts an earlier version left in `$TMPDIR` when it
  loads, and remembers a digest of what it last handed to capture, so a repeated idle
  event still starts no second capture, and a changed conversation of the same length
  does. GHSA-4x4r-q9f2-rgfc.
- **The repr of a server configuration no longer shows the hosted API key.**
  `ServerConfig` kept two of its secrets, `db_key` and `confirm_secret`, out of its repr,
  but not `api_key`, the bearer token for the hosted service in cloud mode. Anything that
  printed the configuration as text printed the token with it: a debug log line, an
  exception message that included the object, or a traceback formatter that shows local
  variables. `api_key` is now kept out of the repr like the other two.
  GHSA-jvw9-7mmg-8qcr.
- **No level of a scope can be `"*"` or the empty string.** A scope's key writes a level
  that is not bound as `*`, and it wrote a level set to `"*"` or `""` the same way. So a
  claim written by a handle bound to `user="*"` or `user=""` had the key of a claim
  written for the whole tenant, and every other user's `get()`, `why()`, `links()` and
  `produced()` returned it, and the turns behind it, while `get_all()` and `search()` did
  not. The same held at the project, agent and session levels, and a document's name
  lookup found such a document for a caller in the scope above it. Building a `Scope` with
  either value at any level now raises `ValueError`, naming the level and the value, so
  every constructor, `scope()`, `bind()`, the scope keywords of every call, a hand-built
  `Episode`, the mem0 layer, the integrations and both hosted clients refuse it. The
  server refuses `MEMVARA_TENANT`, `MEMVARA_USER`, `MEMVARA_AGENT` or `MEMVARA_SESSION`
  set to `*` with a `ConfigError` naming the variable, and an empty one still means unset.
  Rows a store already holds under either value are read back as stored, and no scope a
  caller can build reads them: their key no longer matches an unbound level, a slot read
  does not reach them, a document name lookup compares the scope's columns, and a new turn
  is not taken for a repeat of one of theirs. `docs/UPGRADING.md` says how to find such
  rows. GHSA-9pxq-xw2r-73hp.
- **Erasing a memory through the mem0 layer or an adapter erases every version of it.**
  The mem0 layer's `Memory`, the CrewAI storage and the LangGraph store erase a memory
  their framework deletes when they are built with `on_delete="erase"`. Each erased only
  the claim that held the memory's current value. When a value changes, memvara keeps the
  earlier value as a claim of its own, ended rather than retired, with its own vector and,
  in the mem0 layer, its own source turn. So after the adapter reported the memory
  erased, the earlier text was still on disk, and `history()`, `why()` and a search that
  includes ended claims still returned it. A field that a LangGraph `put` had dropped,
  which is retired, stayed in the same way. Each adapter now erases every version, each
  with its vector and its source turns, and each defines a version by what its framework
  calls one memory. For `Memory.delete()` the versions are the claims the memory's own
  updates link through `invalidated_by`, in its slot: the claims the named one replaced,
  back to the first value, and the claims that replaced it, up to the current value. A
  many-valued fact such as `likes` keeps several memories in one slot, and erasing one of
  them leaves the others. Naming an earlier version's id now erases the whole memory,
  its current value included, and the reply lists the ids it erased under `erased`. For
  a CrewAI record the versions are every claim on the record's slot, and a `reset()` with
  a `scope_prefix` erases them as `delete()` does; `delete()` still counts records. For a
  LangGraph item they are every claim that has held one of its fields, a dropped field
  included. No adapter erases a claim that `Memvara.erase()` would refuse to erase at its
  scope: each erases in its own scope and in the broader scopes it reads, and never in a
  sibling session or agent, a narrower scope or another user's scope, even where such a
  claim shares the slot or is linked into the chain. A record or item with no current
  value, such as one that an earlier delete retired, is still not found by `delete()`,
  and `purge()` erases it. A hosted deployment gives `Memory` no store to read the slot
  from, so there it follows the chain with `history()`, `get()` and `why()`. The
  LangChain chat history erases only with `clear()` and `on_clear="purge"`, which purges
  its whole scope and so already took every version, and the LlamaIndex adapter has no
  deletion. `docs/UPGRADING.md` says who can notice the difference. GHSA-f3q4-8479-2fw4.

- **A store whose embedder record is missing or unreadable now says so when it opens,
  and records the embedder again.** `<db>.embedder.json` names the embedder that wrote a
  store's vectors, and it is the only thing that can tell two embedders of the same width
  apart. When the record was missing or torn on a store that held vectors, opening the
  store with a different embedder of that width raised nothing and warned nothing, and the
  record was never written again, so every later change went unnoticed too. Such an open
  now warns with `EmbedderChangedWarning` that memvara cannot tell whether the embedder in
  use wrote the vectors, and that `mem.reembed()` rebuilds them if it did not. If the open
  goes on, it then records the embedder in use, so the next change is noticed; a warning
  turned into an error stops the open before anything is recorded. Where the record cannot
  be written, a second warning says so, and the first comes back on every open. A record
  that names another width than the stored vectors have is treated as damaged in the same
  way, where before only its name was compared, and so is one whose width is not a JSON
  integer, such as "128", 128.9 or true. The record itself is now written to a temporary
  file and renamed into place, so a crash or a full disk during the write leaves the old
  record or the new one, never half of one. A record kept as a link stays a link, and the
  file it names is the one replaced. In a directory where the account may write the
  existing files but may not add new ones, the record is written in place, as it always
  was. #280.

## [0.16.0] — 2026-09-25

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store moves to schema 16 on
its first open, which re-derives every claim's keys; a build older than this one refuses a
store this one has opened.

### Added

- **CI fails when a published LOCOMO retrieval figure moves.** A new job,
  `retrieval regression`, runs `bench/locomo.py --score retrieval` with no flags and
  compares each category's in-context rate, evidence recall and MRR with
  `bench/expected/locomo_retrieval.json`. It fails on a move of more than 0.1 points overall
  or 1.1 in a category, in either direction, so a change meant to move retrieval commits the
  new figures (`bench/retrieval_regression.py --update`) with the documentation that quotes
  them. The job fetches the 2.8 MB dataset from `snap-research/locomo` on every run, and a
  release now waits on it too.

### Changed

- **`recall()` shows the day each turn was said, and the part of a long turn the question
  asks about.** Every line under the episode header now starts with the turn's day in
  brackets, `- [8 May 2023] …`, written in the same form as the dated header. A turn is
  evidence about *when* only next to its date: "I went to the support group yesterday"
  answers "when did she go" only if the reader can see which day "yesterday" was. On 50
  LOCOMO questions about when something happened, a reader given the blocks without the
  days answered none correctly and a reader given them with the days answered 20, under
  the harness's offline containment judge.
  A turn longer than `RECALL_EPISODE_CHARS` (280) used to be cut to its first 280
  characters. It is now cut to the window that matches the question: the sentence sharing
  the most words with it, and as many of its neighbours as fit, with `…` where text was
  left out (`memvara/retrieve/excerpt.py`). A turn that shares no word with the question is
  cut from its start, exactly as before. Retrieval does not change: the same turns come
  back in the same order. On the 470 answerable LongMemEval-S questions, the gold answer's
  words now reach the 4,000-character context for 50.4% of them, against 44.9% with the
  first 280 characters (`bench/recall_window.py`; the breakdown by question type is in
  `docs/BENCHMARKS.md`). This also applies to document passages, which
  are about 1,000 characters and were shown as their first 280. A ranked read's kept
  turns are still shown whole, now with their day. Each episode line is longer by the
  date, so a `budget=` block holds slightly fewer of them. `RemoteMemvara.recall()`, and
  `memory_recall` on a server backed by the hosted service, return a block the service
  renders, so what they show depends on the service rather than on this release. The
  `include_episodes` description on `memory_recall` says so.
- **A search over one large scope is faster, and returns the same results.** Four store
  reads changed how SQLite reaches their rows, not which rows they return. The vector
  leg's two candidate lists ask for each scope separately instead of through one `OR` of
  all of them, and the turn list reads a new covering index, `ep_cover`, instead of the
  table. Both lexical legs join the text index to its table on rowid instead of on the id
  the index row stores, which meant reading each match's text back out of the index. The
  vector index looks up its candidates' rows in one vectorised pass. With 199,499
  LongMemEval-S turns and 100,000 claims in one scope, `search(k=12,
  include_episodes=True)` went from a median of 738 ms to 470 ms, and from 1,071 ms to
  557 ms at the 95th percentile (`bench/scale.py`, new; `docs/BENCHMARKS.md` has each
  read). An existing store builds `ep_cover` the first time this version opens it, about
  1.7 s and 10 MB per 190,000 turns. `docs/UPGRADING.md` has that, and the repair for a
  store whose text index was copied out of line with its rows.
- **`LocalEmbedder()` loads `BAAI/bge-small-en-v1.5`, and a store keeps the model that
  wrote it.** bge-small replaces `sentence-transformers/all-MiniLM-L6-v2` as the default
  local model. Over the 1,531 evidence-labelled LOCOMO questions with the local embedder,
  R@12 rose from 62.7 to 68.2, R@1 from 28.5 to 33.2 and MRR from 44.4 to 49.4, ahead in
  every category. Ingest took 192 s against 98 s and the median read 29.3 ms against
  17.3 ms, on one CPU thread (`docs/BENCHMARKS.md`). Both models are 384 dimensions, so
  only the name in a store's fingerprint tells their vectors apart. `Memvara()` with no
  embedder, and the MCP server's `MEMVARA_EMBEDDER=local`, therefore load the local
  model the store's fingerprint names, and the new default only for a store that names
  none. A store with 384-wide vectors and no fingerprint keeps MiniLM. `LocalEmbedder()`
  constructed by hand on a store another local model wrote now raises
  `EmbedderMismatchError` naming the model to pass, where a same-width swap only warns,
  and still does when the model is named. `docs/UPGRADING.md` has each case.
- **The grounding rescue and the duplicate merge read a cosine on the embedder's own
  scale.** Both compare a cosine with a fixed number, and both numbers were measured under
  MiniLM. bge-small scores an invented value against a turn it has nothing to do with at
  a median of 0.44, where MiniLM scores 0.02, so at the rescue's 0.40 it would keep 84%
  of the inventions the rescue exists to refuse. It scores two values one digit apart as
  high as 0.995, so at the merge's 0.97 it would fold them into one claim.
  `memvara/embed/calibration.py` holds the thresholds per embedding space: bge-small gets
  0.65 and 0.99, MiniLM keeps 0.40 and merges at 0.985 (below), and every other
  embedder keeps 0.40 and 0.97, so nothing moves for them.
  `Consolidator.merge_duplicates()` and `merge_pass()` take `threshold=None` by default,
  meaning the calibrated value; a threshold passed explicitly still decides.
  `bench/embedder_calibration.py` is the measurement, over pairs written for it, because
  the original eval behind 0.40 is not in this repository.
- **The vector leg over turns ranks each scope's turns from memory.** `SQLiteStore` keeps,
  per scope, the ids, times and matrix rows of the turns that have a vector, in the order
  SQL returns them, and cuts that list at the instant asked about by binary search instead
  of asking SQLite for the candidates and looking each one up. It returns the same turns in
  the same order. With 199,499 turns and 100,000 claims in one scope,
  `vector_search_episodes` went from a median of 220 ms to 54 ms and `search(k=12,
  include_episodes=True)` from 450 ms to 284 ms, and with 189,520 turns and few claims
  from 258 ms to 107 ms (`bench/scale.py`). Every commit empties the lists, and so does
  another process's commit once a search notices it, so the first search after a write
  rebuilds what it needs and costs about what every search did before: 471 ms against
  450 to 472 ms with 100,000 claims, and 268 ms against 258 ms with few.
  A filtered read and a read inside `batch()` still ask SQLite. The lists hold at most
  1,000,000 turns across all scopes, at about 100 bytes a turn; `docs/UPGRADING.md` has
  the memory this costs.
- **A search runs each stage's vector leg beside its lexical leg.** On a `SQLiteStore` with
  a file, outside `batch()`, the claim stage and the turn stage each hand their vector leg
  to a pool thread and run their lexical leg themselves, so a stage costs the longer of its
  two legs rather than their sum. Results are unchanged, and the query is still embedded
  once, on the thread that called `search()`. With each scope's turns already kept in
  memory, `search(k=12, include_episodes=True)` went from a median of 286 ms to 245 to
  254 ms with 199,499 turns and 100,000 claims in one scope, and from 100 ms to 64 to
  65 ms with 189,520 turns and few claims (`bench/scale.py`, two runs). Each retriever
  keeps up to three threads for this, each with its own SQLite read connection, and runs
  the leg itself when all three are busy; a `Store` of your own keeps both legs on one
  thread.
- **A search embeds its query the way bge expects a query.** `LocalEmbedder` puts the
  instruction bge's English models are trained to see before a search query, "Represent
  this sentence for searching relevant passages: ", before every query a search embeds,
  and before nothing a store keeps. Over 100 LongMemEval-S questions, whose sessions run
  to thousands of words, evidence recall at 5 rose from 67.5 to 72.2 and MRR from 45.4 to
  48.4; over LOCOMO's 1,531, whose turns are a sentence or two, R@12 stayed at 68.2
  (`bench/longmemeval.py --dataset s --shuffle 7 --limit 100` and `bench/locomo.py`, both
  with `--score retrieval --embedder local`). Stored vectors do not change, so no store
  needs re-embedding. The retriever and the agentic writer's search tool call the new
  `memvara.embed.encode_queries(embedder, texts)`, which uses an embedder's own
  `encode_queries` method when it has one and `encode` otherwise, and `CachedEmbedder`
  passes it through, caching a text's query vector apart from its passage vector. A
  result's score moves with the cosine, so check a `min_score` you tuned under bge-small;
  `docs/UPGRADING.md` has how far.
- **The lexical leg over turns reads only the turns it ranks best.** `lexical_search_episodes`
  used to read the row of every turn that matched the query, for its scope, its time and the
  tie-break, before it ranked them. It now ranks the matches inside the text index and reads
  the best 100, or four for each row asked for when that is more. When those rows prove the
  answer it returns them, the same turns in the same order as before, and otherwise it runs
  the full query. With 189,520 turns and few claims in one scope, the leg went from a median
  of 55 ms to 23 to 26 ms and from 149 ms to 70 to 74 ms at the 95th percentile, and
  `search(k=12, include_episodes=True)` from 69 ms to 51 to 59 ms and from 186 ms to 88 to
  103 ms (`bench/scale.py`, two runs). With 199,499 turns and 100,000 claims, a search's
  median stays about 250 ms and its 95th percentile went from 384 ms to 287 to 303 ms. A
  filtered read still runs the full query. A search whose scopes hold few of the store's
  matching turns pays for both statements, so after one does, the next 16 searches of those
  scopes run the full query directly; a read pinned to an instant counts its own.
- **The vector leg over claims ranks each scope's claims from memory.** For a read of the
  present, without a filter and outside `batch()`, `SQLiteStore` keeps per scope and per set
  of states the ids and matrix rows of the claims the read can see, in the order SQL returns
  them, instead of asking SQLite for the candidate list on every search. It returns the same
  claims in the same order. A list is kept until the next commit, or until the clock reaches
  the next instant at which a claim of the same tenant starts, ends, is retired, expires or
  becomes known, which a new index, `cl_last_change`, finds with one seek. With 199,499
  turns and 100,000 claims in one scope, `vector_search` went from a median of 166 to 168 ms
  to 68 to 69 ms, and `search(k=12, include_episodes=True)` from 233 ms to 132 to 136 ms
  (`bench/scale.py`, two runs each). The claim leg after a write costs what it did before. A
  read pinned to an instant still asks SQLite. The lists hold at most 1,000,000 claims, at
  about 90 bytes each. An existing store builds `cl_last_change` the first time this
  version opens it, in about 0.1 s and 2.5 MB per 100,000 claims, and a claim write costs
  about 5% more for it; `docs/UPGRADING.md` has both.
- **The duplicate merge never folds two values whose numbers differ, and merges at 0.985
  under MiniLM.** In a slot that holds many values, "appointment on 2023-05-01" and
  "appointment on 2023-05-02" are both true, and a merge between them retired one. No
  threshold prevents that: MiniLM scores those two dates at 0.997 and bge-small two numpy
  versions at 0.995, and at 0.995 neither folds any of 26 restatements. So `merge_pass()`
  now refuses two claims whose objects hold different numbers, in every embedding space
  and whatever their cosine. It compares the numbers in order and without leading zeros,
  so "09:30" and "9:30" can still fold and "85,000" and "85000" never can. That leaves
  the threshold to separate values a letter or a word apart. MiniLM scores the closest of
  those, two booking references, at 0.979, and at 0.97 folded 4 of 24 such pairs. Its
  threshold is now 0.985, which folds none of them. The cost falls on restatements: under
  MiniLM, 22 of the 24 that hold the same numbers score below 0.979, so at 0.985 the merge
  folds 1 of them, "grey" and "gray", where 0.97 folded 4. bge-small keeps 0.99, which
  folds none of the 24 different values and 3 of the 24 restatements.
  `bench/embedder_calibration.py` grew from 14 to 69 pairs of different values for this,
  and its 8 restatements are replaced by 26. None of the 8 could reach the merge: 6
  differed only in case, punctuation or a leading article, which the write path already
  treats as one value, and 2 changed the predicate. The script can now measure
  `HashingEmbedder`, which folds none of the 69 and none of the 26 at any threshold
  measured. A MiniLM store merges less from its next consolidation on, and merges already
  made stay made; `docs/UPGRADING.md` shows how to find them.

### Fixed

- **`add()` no longer reads a turn that states a new value in a stored claim's words as
  a repeat of that claim.** Before extracting from a turn, the write path compares it
  with the nearest live claim, and a turn close enough counts as a restatement: the
  claim gains an observation and nothing is extracted. That check used 0.97 under every
  embedder and ignored numbers, so "user has appointment on 2024-03-15" reinforced the
  claim for 2024-03-14 under MiniLM and under bge-small, and the new date was never
  stored. The check now reads the merge's threshold for the embedder's space (0.985 for
  all-MiniLM-L6-v2, 0.99 for bge-small-en-v1.5, 0.97 for any other), and never counts a
  turn whose numbers differ from the claim's text, the rule the merge already applies.
  Over the 69 pairs of different values in `bench/embedder_calibration.py`, 0.97 read the
  second value as a restatement 22 times under MiniLM and 19 times under bge-small; the
  check now reads none of them that way. None of the bench's 16 first-person turns comes
  near either threshold; the highest scores 0.944 against its claim.
  `WritePipeline(near_dup_threshold=)` and `Memvara(write_near_dup_threshold=)` now
  default to `None`, the calibrated value, and a number passed in is still used as given.
  The digit reader behind the rule moves from `consolidate/merge.py` to
  `embed/calibration.numbers`. `docs/UPGRADING.md` shows how to find values an earlier
  version lost this way.
- **Two values that differ only by a `+`, `#` or `-` at the end of a name are two values.**
  `entity_key()` dropped every punctuation mark, so "C++", "C#" and "C" folded to one key,
  and so did the blood types "A+" and "A-". `value_key` and `fact_key` are built from that
  key. So `remember("user", "uses", "C#")` after "C++" recorded a second observation of
  "C++" instead of a second value, and in a slot that holds one value, "A-" after "A+"
  reinforced "A+" instead of replacing it. The fold now keeps a trailing `+` on any word
  (`C++`, `Disney+`, `18+`), a trailing `#` on a word of one or two letters (`C#`, `F#`),
  and one trailing `-` on a word of one or two letters (`A-`, `AB-`). The minus sign U+2212
  counts as `-`. Inside a word the symbols still separate, so "x-ray" and "X ray" are still
  one value. `SQLiteStore` moves to schema version 16, and the first open of an older file
  re-derives every claim's keys with the new fold. A value that an earlier version
  recorded as a repeat of another stays recorded that way; `docs/UPGRADING.md` shows how
  to find those.
- **`entity_key()` strips every leading "the", so a key folds to itself.** It stripped
  only the first, so "the the band" folded to "the band", which folds again to "band".
  `Claim.fact_key` folds the subject's key again, so a claim about "The The Band" had the
  key `the band` while it sat in the slot of `band`. Every leading "the" now goes until one
  word is left: "The The Band" folds to `band`, and "The The" still folds to `the`. Only a
  name that starts with "the" twice once legal forms such as "Inc" are dropped, and has a
  third word, changes key, and the schema 16 re-derivation above re-keys it on the first
  open.
- **A test no longer removes `SQLiteStore.episodes_near` for the rest of the test run.**
  `test_a_store_that_cannot_rank_on_time_simply_runs_the_other_two_legs` in
  `tests/test_temporal.py` hid the method with `del type(mem.store).episodes_near` and never
  put it back. Every later test file saw a `SQLiteStore` without it: a direct call raised
  `AttributeError`, and `search()` ran without the temporal leg without saying so. The full
  suite passed only because no later file called the method directly. The test now hides it
  through `monkeypatch`, which restores it afterwards, and searches at an instant the
  temporal leg would rank, so it fails if the leg runs.
- **The check that compares the hosted deployment's tools with this library's skips when
  any of its requests fails.** `test_the_deployment_serves_the_tools_this_library_declares`
  asks `app.memvara.dev` for its tool list in three requests, and is meant to skip when the
  deployment cannot be asked. Only the first request turned a network error into a skip,
  so a timeout on the second failed a CI job on a pull request that did not touch the test.
  All three requests now do, and so does an answer that breaks off (`IncompleteRead`) or is
  not HTTP (`BadStatusLine`). The skip message names the request. A different tool list
  still fails the test.
- **A process that searched before the store held any vector now finds the vectors other
  processes write.** `add_episode` and `set_episode_embedding` commit separately, so a
  search in another process can land between them, with a turn to rank and no vector in
  the store. `SQLiteStore` then marked its vector index loaded with no width. When other
  processes later wrote vectors, the refresh mapped them with no matrix to score them in,
  so the vector leg returned nothing until the process wrote a vector itself or restarted.
  The lexical leg kept answering, so the only sign was worse ranking. On an encrypted store
  the refresh raised `AssertionError` instead, on the first search after each commit by
  another process. The index now counts as loaded only once it has found a vector. Until
  then, each search with a candidate to rank loads it again, at the cost of one census
  query under the write lock.
- **Re-embedding a store no longer crashes the other processes that have it open.**
  `SQLiteStore.clear_embeddings()`, which `reembed()` calls first, truncated the vector
  file, and a process that still mapped it died with SIGBUS on its next vector search: exit
  code -7 on Linux, with no exception to catch. An encrypted store did not crash, but kept
  returning the vectors that had been cleared. `clear_embeddings()` now raises the new
  `StoreInUseError`, having changed nothing, while another process or another
  `SQLiteStore` in the same process has the store open. To tell, every file-backed store
  holds a shared lock on a new, empty `<db>.lock` file while it is open, and a clear takes
  it exclusively. A store that opens during a clear waits for it, for up to 60 seconds.
  A `Memvara` whose construction fails now closes the store it opened, unless what failed
  was the expired-claims sweep at open, and a store that failed to open, or that nothing
  refers to any more, does not count as open.
  `docs/UPGRADING.md` says what to stop before re-embedding.

## [0.15.0] — 2026-09-24

**Connected MCP sessions keep the old tool list until they reconnect.** This release adds
six tools (`memory_add_document`, `memory_get_document`, `memory_list_documents`,
`memory_delete_document`, `memory_profile` and `memory_link`), and a session left open
keeps the list it negotiated when it connected, so the new tools are absent rather than
erroring until the client reconnects.

Upgrading notes are in `docs/UPGRADING.md`. The local SQLite store moves to schema 15 on
its first open; a build older than this one refuses a store this one has opened.

### Added

- **Agentic extraction, off by default.** `WritePipeline(agentic_extraction=True)`,
  `Memvara(write_agentic_extraction=True)` or `MEMVARA_FEATURE_AGENTIC_EXTRACTION=1` on the
  MCP server replaces tier 2's single `llm.extract()` call with a tool loop
  (`memvara.write.agentic.AgenticExtractor`). The model can call `search_memories(query,
  k)` and `get_claim(claim_id)` to read what this write's scope can see, and proposes
  changes with `propose_claim`, `propose_end(claim_id, reason, source_index)`,
  `propose_supersede(claim_id, reason, …)` and `propose_link(from_ref, to_ref,
  relation)`. Proposals are not writes. A proposed memory passes the pollution guard, the
  closed vocabulary, predicate acquisition and the grounding check, and then
  `Reconciler.apply`, which decides duplicates, conflicts and supersession as before. A
  proposed end becomes a retraction with `close="ended"` and the model's reason, so it
  ends a memory and never retires or erases one. A proposed link becomes a `claim_links`
  row. `propose_claim` also takes `expires_at`, an ISO 8601 date or instant the turn
  names, refused when it is not in the future as `remember()` refuses it, and carried to
  the reconciler on the claim. A proposal is refused when it names a memory the model did
  not read in this run
  (`not_read`), ends or replaces a memory in a broader scope than the write, such as a
  user-wide memory from a write inside one project (`broader_scope`), cannot be
  shaped (`invalid`), or restates the extractor's instructions (`instruction_echo`); a
  valid proposal the write path did not carry out, such as a replacement the reconciler
  stored beside the old value, is `not_applied`. All five land on the new
  `WriteReceipt.proposals_refused` as `RefusedProposal(tool, target, reason)`. The rules
  are the system message, with the project's extraction guidance appended as for the
  single call, and the turns are a user message inside `<content>` tags,
  described as data, and a turn cannot close the tag. At most 12 answers, 8,192 output
  tokens per answer, one retry per answer, and 25 seconds per run in `add()`, where a
  caller is waiting, or 180 seconds in `reextract()`, which a background worker runs;
  the shorter budget keeps a synchronous `memory_add` inside an MCP client's tool
  timeout; every request is counted
  in `llm_calls`. The batch falls back to the single call, and the new
  `WriteReceipt.agentic_fallback` says why, when the backend cannot run tools
  (`unsupported`), on `timeout`, on an answer that cannot be used twice in a row
  (`malformed`), when the model is still calling tools after 12 answers (`step_limit`), on
  a request that fails twice (`error`), or when a batch spans two scopes (`mixed_scope`).
  New telemetry series `write.agentic` and `write.agentic_refused`, and the MCP write
  tools add a note line for each. It ships off because its release bar, no fewer claims
  and no more duplicates than single-call extraction on `demo/harness.py` and judged
  LongMemEval accuracy within the reader's noise floor, has not been measured.
- **`bench/extraction_bar.py`, the measurement for that release bar.** `claims` writes the
  demo's support history into two stores with the same extraction model, one with
  `agentic_extraction` off and one with it on, and reports claims written, duplicates
  left, and every fallback and refused proposal by reason. `longmemeval` does the same over
  the 199-question LongMemEval-S sample, whose ids are now in
  `bench/samples/longmemeval_s_199.txt`, and compares judged accuracy against the
  8-question noise floor. `--write-path worker` reproduces the hosted worker: store with no
  model, then read through `reextract()`. `bench/longmemeval.py`'s `build_memory` takes
  `options=`, further `Memvara` arguments, for it. No run against a model has been made.
- **`llm.ToolChat`, a protocol for tool-using conversations.** `run_tools(system,
  messages, tools, *, max_steps, timeout, usage=None) -> ToolRun`, with `Message`,
  `ToolSpec`, `ToolRun`, `ToolRunError`, `ToolRunTimeout` and `MalformedToolOutput` in
  `memvara.llm.base`. `AnthropicLLM` and `OpenAILLM` implement it with each provider's
  native tool calling and strict tool schemas; the SDKs stay optional imports. It is its
  own protocol, so a backend written before it is still an `LLM`.
- **`Reconciler.apply(..., reason=None)`** records a closure reason on whatever the
  candidate closes, by supersession or by retraction. It changes nothing the reconciler
  decides.
- **Agentic capture in the plugin.** When a turn ends, the capture hook runs the headless
  agent command with read-only access to the user's memory. The model may search up to
  four times, then returns proposals: a new fact, a supersede of a stored claim id with a
  new value and a reason, an end of a claim id with a reason, or an `extends` or
  `derives` link between two claims. The model cannot write. The hook checks each
  proposal with the same rules as a single-call fact (`extract.vet`), refuses any claim id
  that did not appear in a tool result during the run, refuses an object that repeats the
  extractor's own rules or comes only from the earlier turns, and applies the rest with
  `remember` (with `replaces` for a supersede), `memory_end` and `memory_link`. The model
  sees up to 4,000 characters of the earlier turns for reference; only the new turn is
  mined. The rules are the system prompt and the conversation is a delimited data block.
  The run connects only to the memvara server (hosted with the hooks' own key, or the
  client's local server block), has no built-in tools, and is stopped at the fifth tool
  call or after 60 seconds. If it cannot use the store, fails or times out, the turn falls
  back to the single-call extraction and `capture.log` says why; the capture alert still
  fires when the single-call extraction fails too. `expires_at` is passed only to a store
  whose `remember` takes it. The switch is `agentic_capture`, on by default, in
  `FEATURE_DEFAULTS` and the hooks' copy. It runs only on a host whose first extractor is
  the headless agent command. The capture hook's timeout on Claude Code is now 180
  seconds. Measured on nine synthetic turns replayed twice
  (`tests/fixtures/agentic_capture/replay.py`): it made 12 of 14 expected changes against
  7 of 14 for the single call, ended 6 of 6 stored values the turns changed against 2 of
  6, and wrote 4 unwanted claims against 6. A turn cost a mean 19,436 input and 1,163
  output tokens and 17.3 seconds, against 45,258, 1,272 and 19.6 for the single call on the
  same machine; the single call's input is that high because it loads the user's
  instruction files and plugins, and with small ones it is about 21,000, which is then
  about what an agentic turn costs. The run's searches are plain reads: its local server
  starts with `MEMVARA_FEATURE_QUERY_REWRITE=0` and `MEMVARA_FEATURE_SYNTHESIS=0`, and the
  hosted config sends `Memvara-Read-Stages: plain`, which the hosted service does not read
  yet. The run's config file holds a credential, so every capture and every session start
  delete any left behind by a killed hook once it is older than twice the run's timeout.
  See `plugin/hooks/lib/agentic.py` and section 3.7 of the phase 3 design.
- **A claim can be written to be erased at a set time.** `remember()` takes `expires_at`
  and `expire_reason`, and so does the `memory_remember` tool. Once `expires_at` passes,
  `Memvara.erase_expired(now=None)` erases the claim through the path `erase()` uses: the
  row, its text index entry and its vector are deleted, the store's erasure record is
  written in the same transaction, and `prove_erased` checks the disk. It returns one
  `ErasedClaim` per claim (`claim_id`, `scope`, `expires_at`, `expire_reason`, `proof`,
  and no copy of the fact). It covers every tenant in the store, keeps the claim's source
  turns as `erase()` does by default, and re-reads each claim just before erasing it so a
  later write that moved the expiry wins. It runs when a `Memvara` opens a store and
  hourly while the MCP server's `serve()` loop runs, except on a read-only server, which
  writes nothing. Reads do not wait for it: from the instant `expires_at` passes, the
  claim is left out of `search()`, `recall()`, `get()`, `get_all()`, `count()`,
  `history()`, `why()` and every other read, inside the SQLite query where the limit is
  applied, and a later write of the same fact is stored as a new claim rather than
  reinforcing the one due for erasure. `expires_at` must be in the future when written
  (`ValueError`, and a tool error naming the argument), and `expire_reason` without it is
  refused; `expire_reason` is at most 500 characters. Writing a fact the store already
  holds with an `expires_at` puts the expiry on the claim on record when that claim is in
  exactly the same scope, and a repeat without one leaves it. When the claim on record is
  in another project, agent or session, the repeat is stored as its own claim in its own
  scope, so the expiry never reaches a claim another scope relies on. `expires_at` is not `valid_to`: a claim whose `valid_to` has passed is
  ended and kept, and ended, superseded and retired claims are never erased by the engine
  unless they carry an `expires_at`. Invariant 3 in `docs/INTERNALS.md` is rewritten to
  say so. The `expiry_erasure` switch (`Memvara(expiry_erasure=False)`,
  `MEMVARA_FEATURE_EXPIRY_ERASURE=0`) stops both sweeps and the hiding; the date is still
  stored, the tool's argument descriptions then say nothing will be erased, and
  `erase_expired()` called by name still erases. `Memvara(sweep_expired=False)` skips only
  the sweep at open, which is what a read-only MCP server passes. `AsyncMemvara.erase_expired` is the async twin. The hosted
  clients send both fields only when set and hydrate them from a response that carries
  them; a deployment from before this refuses them with 422. `Store.expired_claims(now)`
  is a new optional store method (`OMITTABLE`); `RemoteStore` has it as a stub that
  raises, because the deployment runs its own sweep. SQLite stores move to schema 15,
  which adds the two nullable columns and a partial index over `expires_at`; nothing is
  backfilled.
- **Per-project extraction guidance.** `Guidance(context=..., include=[...],
  exclude=[...])` (`memvara.llm.guidance`, exported as `memvara.Guidance`) describes what
  one project wants extracted: `context` at most 1,500 characters, and each list at most
  20 rules of 200 characters. Anything longer, a blank rule, or a string where a list
  belongs raises `GuidanceError` rather than being cut. `with_guidance(system, guidance)`
  appends it to a system message under a fixed heading and returns the message unchanged
  for `None` or an empty guidance; any extractor that sends its own system message can
  call it. `LLM.extract()` takes `guidance=`, and `AnthropicLLM` and `OpenAILLM` append it
  to their extraction prompt, which for `OpenAILLM` includes a replacement prompt from
  `MEMVARA_LLM_EXTRACT_SYSTEM`. The guidance goes in the system message only, never beside
  the turns. `Memvara(write_guidance=...)` hands it to the write pipeline
  (`WritePipeline.guidance`), which passes it to a backend that sets
  `accepts_guidance = True` and refuses it with `TypeError` for one that does not. The
  MCP server reads a TOML file with the three fields from `MEMVARA_EXTRACT_GUIDANCE`,
  checks it at startup, refuses an unknown key, refuses the variable with
  `MEMVARA_LLM=none` and under `MEMVARA_MODE=cloud`, and needs Python 3.11 or later for
  the file. The `extraction_guidance` switch (`MEMVARA_FEATURE_EXTRACTION_GUIDANCE=0`)
  leaves the guidance out.
- **Query rewrite on `search()` and `recall()`.** Before retrieval, one call to the
  configured chat backend sends the query and today's date, and reads back JSON with up
  to three alternative queries and an optional date range. The original query and each
  alternative are retrieved with every other argument unchanged, and the lists are fused
  with reciprocal-rank fusion. The date range becomes the read's `valid_at`, set to
  23:59:59 UTC on the range's last day, unless the caller passed `valid_at` or `as_of`
  (the caller always wins) or the range ends today or later. On a ranked read, only the
  original query goes to the selector and the turns it kept stay first. The call has a
  10-second deadline. `SearchResults.rewrite` and `RecallResult.rewrite` carry a
  `Rewrite` record with `outcome` (`applied`, `fallback`, `key_rejected`, `disabled`,
  `unconfigured`), `reason` (`timeout`, `error`, `provider` or `malformed`, for a
  fallback), `status`, `queries`, `date_from`, `date_to` and the `valid_at` the read used.
  Every outcome but `applied` serves the plain read. It is on by default when `llm=`
  implements `Chat`; `search(query_rewrite=False)` skips it for one read, and
  `Memvara(query_rewrite=False)` switches it off (outcome `disabled`, which a call asking
  for a rewrite cannot override). `read_rewriter=` replaces the built `QueryRewriter`.
  The alternative phrasings run on up to three threads beside the original query, all
  phrasings are embedded in one `encode()` call, each query is embedded once per pass
  rather than once per vector leg, and a configured reranker runs once, on the fused
  list. A rewritten read is observed once in the retrieval telemetry, and its
  `retrieval.latency_ms` includes the model call. A read with `k=0` makes no call.
- **Synthesis on `recall()`.** `recall(synthesize=True)` sends the rendered notes and the
  question to one chat call and puts a summary of at most three sentences above the
  notes, under `Memvara.RECALL_SYNTHESIS_HEADER`, which names it as a model's reading of
  the notes and as reference data. Every note is still returned. When no summary was
  written, the block starts with `(summary not written — <outcome>.)` instead, with the
  reason after a fallback's outcome (`fallback: timeout`); the line and
  `RecallResult.synthesis` always name the same outcome. With a `budget`, the notes are
  fitted first, keeping room for the summary (`RECALL_SUMMARY_RESERVE`, 600 characters),
  and the summary is written from exactly the notes that fitted, never from notes the
  block does not show. If not even one note fits beside a summary, no call is made; if
  the summary that comes back does not fit, it is left out. Either way the outcome is
  `fallback` with reason `budget` and the notice line takes its place. The prompt carries
  the notes as rendered, including a ranked read's `RECALL_UNRANKED` line. A
  recall with no notes makes no call. `RecallResult.synthesis` carries a `Synthesis`
  record with `outcome`, `reason`, `status` and `text`. `Memvara(synthesis=False)`
  switches it off, and `synthesizer=` replaces the built `Synthesizer`.
- **`memvara.select.QueryRewriter` and `memvara.select.Synthesizer`**, in
  `memvara/select/stages.py`, each wrapping a `Chat` backend with a 10-second deadline and
  the outcome rules `ModelSelector` uses: 401 and 403 are `key_rejected`, a reply after
  the deadline is a `timeout`, an exception with an HTTP status is `provider`, anything
  else is `error`, and a reply that is not the expected JSON is `malformed`. All three
  stages now share one chat call (`memvara.select.chat.call_chat`), one base class
  (`ChatStage`, whose `admit()` a deployment overrides to cap concurrent model calls) and
  one outcome record base (`StageOutcome`, with `OUTCOMES` naming the five outcomes). A
  rewrite or synthesis refused admission with `SelectorBusy` is a `fallback` with reason
  `busy` and the read goes on; a ranked read is still refused outright.
- **Telemetry for the two stages**, emitted as the ranked stage's is and tagged
  `stage=rewrite` or `stage=synthesis`: `retrieval.model_query` per answered call,
  `retrieval.model_fallback` and `retrieval.model_refused` otherwise,
  `retrieval.tokens_in` and `retrieval.tokens_out`, and two new timers,
  `retrieval.rewrite_ms` and `retrieval.synthesis_ms`.
- **`memvara.select.PLAIN_READ`**, the keyword arguments for a read that must not call a
  model: `search(..., **PLAIN_READ)`, `recall(..., **PLAIN_READ)` or
  `Memvara(..., **PLAIN_READ)`. `forget_matching()`, `profile()` (sync and async),
  `ask()`, the LangGraph store's ranked search, the benchmark harnesses, the demo, and the
  plugin's session-start and warm-up reads use it. A test fails when a new `search()` or
  `recall()` call in the library, `bench/`, `demo/` or the hooks does not say which kind
  of read it is, and another fails when a new call site that can reach a model appears
  anywhere in the package.
- **`Memory.search(rewrite=False)` on the mem0 shim.** The shim stays deterministic by
  default, as mem0's `search()` is; `rewrite=True` turns the query rewrite on for one
  search. `bench/evalkit.py`'s `retrieve()` and `retrieval_pass()` take
  `query_rewrite=False` for the same reason.
- **Two feature switches, `query_rewrite` and `synthesis`**, in `FEATURES` and read from
  `MEMVARA_FEATURE_QUERY_REWRITE` and `MEMVARA_FEATURE_SYNTHESIS`. Off, the local store is
  built with that stage off, and the MCP tools no longer offer its argument.
- **MCP arguments.** `memory_search` and `memory_recall` take `query_rewrite` (default
  true), and `memory_recall` takes `synthesize` (default false). `memory_search` adds a
  line under its header naming the extra phrasings it searched and, when the question's
  dates were used, the day the read describes. When such a dated read finds nothing,
  both tools' "no stored memory matched" reply names that day.
- **`RemoteMemvara` and `AsyncRemoteMemvara`** take the same arguments. `query_rewrite` is
  sent only as `false`, when a caller opts out, and `synthesize` only when it is true. A
  deployment from before `query_rewrite` refuses it (422) and never rewrites anyway, so
  the read is sent again without it; a refused `synthesize` is raised, because the
  summary cannot be written. `SearchResults.rewrite` is read off the response's `rewrite`
  object, whose dates are `YYYY-MM-DD` strings; `hydrate.rewrite()` decodes it and
  refuses a range that is not complete (both dates, and `valid_at` only beside them).
  `Memvara(api_key=..., query_rewrite=True)` and `synthesis=True` are accepted, since the
  deployment decides; `False` is refused with a pointer to the per-call switch. The
  hosted deployment does not serve these fields yet.
- **`AsyncMemvara.search()` and `.recall()` run on their own pool** of
  `memvara.aio.READ_THREADS` (8) threads, because a read can now wait on a model for
  seconds and would otherwise hold a thread of the loop's shared default executor.
- **Encryption at rest for a local store, vectors included.** `SQLiteStore(path,
  encryption=True)` and `Memvara(path, encryption=True)` create a new store whose
  database is encrypted by SQLCipher and whose vector file has every row encrypted with
  AES-256-GCM, each record bound to its row number and to the id of the claim or episode
  it belongs to. A record moved to another row, edited, cut short or written with another
  key fails to open with an `EncryptionError` naming the file, and deleting the vector file
  is always safe because the database holds every vector. The vectors are decrypted into
  memory on the first search instead of being memory-mapped. The key is a 32-byte key read
  from the OS keychain (service `memvara`, account `db-key`), then `MEMVARA_DB_KEY`, then
  `~/.memvara/db.key`, where one is generated with mode 0600 when a new store needs one;
  a key from that file is announced with an `EncryptionWarning` at every open, which on
  POSIX also names a mode that lets other users read it. The key file is written to a
  temporary file and linked into place, so it is never replaced and never seen half
  written. `key=` passes a key directly, and `key_env=` (on `SQLiteStore` and `Memvara`)
  is the mapping `MEMVARA_DB_KEY` is read from instead of `os.environ`. The MCP server
  passes the environment it was configured from, so the plugin's hooks, which read the
  client's server block, find a key that is set only there. The vector file's key is
  derived from the database's own salt, so two processes that rewrite a missing vector
  file at the same moment agree on it. **A store whose key is lost cannot be read.** `SQLiteStore.encrypted` and
  `SQLiteStore.key_source` say which kind of store it is and where the key came from,
  never the key. An existing file opens as whatever it is, whatever `encryption` says. It
  needs `pip install 'memvara[encrypt]'` (`sqlcipher3`, `cryptography`, `keyring`).
  `EncryptionError` and `EncryptionWarning` are exported from `memvara`. Postgres is
  unchanged: its encryption belongs to its operator.
- **`memvara encrypt PATH` converts an existing store in place**, vectors included. It
  exports the database into an encrypted copy, writes the encrypted vector file, reads
  every vector back, compares the row counts, and only then renames the copy over the
  original; a failure before the rename leaves the original byte for byte as it was. It
  refuses while another process has the store open. **`memvara encrypt --export-key`**
  prints the key, alone, on stdout, for a backup.
- **`bench/encryption.py`** measures write latency, search latency, open time and peak
  memory for the same store unencrypted and encrypted.
- **A document store.** `Memvara.add_document(content | url=, custom_id=, title=,
  filepath=, mime=, meta=, extract=True)` stores a document whole and returns a
  `Document`. The text is split into chunks of about 1,000 characters at sentence
  boundaries, each repeating up to 150 characters from the end of the one before, and
  each chunk is stored as a `role="system"` episode marked with the document's id, so
  `search(include_episodes=True)` and `recall(include_episodes=True)` find passages
  from it. `get_document`, `list_documents` (newest first, one page at a time, filtered
  by `filepath_prefix` and `status` in the store), `update_document`, `delete_document`,
  `delete_documents` and `document_status` complete the set, on `ScopedMemvara`,
  `AsyncMemvara` and `RemoteMemvara` as well.
  - **Adding a document with a `custom_id` that already exists in the scope updates
    it.** Each new chunk is matched to an old one by the digest of its text, not by its
    position. A matched chunk keeps its episode, its vector and the memories that cite
    it; only new chunks are read by the write pipeline. Chunk boundaries are placed by
    local content rather than by counting from the top, so an edit near the top of a
    long document usually changes the chunks it touches and the one after it.
  - **Deleting a document erases its text and retires, never erases, the memories it
    was the only source of.** The document row, its chunks and their episodes are
    erased. A claim whose every source was one of those episodes is retired with the
    reason "source document deleted"; a claim with another source keeps it.
    `DeleteResult` lists both.
  - **New chunks are read for facts**, and the claims found cite the chunk. The salience
    gate accepts a document chunk whatever its role; the fast path does not run on one,
    because it reads first-person sentences as the user's own, so facts come from the
    model tier. `status` is `done` when every chunk has been read, `stored` when a chunk
    was kept unread with `extract=False` (a later `reextract()` sweep keeps that choice),
    or `failed` with an `error`. Adding a failed or `stored` document again with
    extraction on reads the chunks no claim cites yet. A document in any state is stored
    and searchable.
  - **A chunk episode belongs to its document.** `erase(sources=True)`, `erase_episode`
    and `erase_episodes` keep an episode a document still lists, so only
    `delete_document`, a re-ingest and `purge` remove a document's text. `purge` reports
    `documents` and `document_chunks` beside its four other counts.
  - Two concurrent adds of one `custom_id` store one document: the lookup and the write
    share a transaction. `update_document(mime=)` names the type of new content; left
    out, bytes are handed to ingestion to detect.
  - A URL, `bytes`, HTML or any non-text type goes through `memvara.ingest.extract()`,
    with `Memvara(url_fetcher=)` (the MCP server passes one carrying
    `MEMVARA_NAT64_PREFIXES`), the instance's model backend for media, and the
    `ingest_urls` and `ingest_media` switches, which `Memvara(ingest_urls=,
    ingest_media=)` and `MEMVARA_FEATURE_INGEST_URLS=0` / `..._INGEST_MEDIA=0` set. A
    failure raises `IngestError` and stores nothing. Plain text and Markdown are stored
    as they are.
  - Four MCP tools: `memory_add_document`, `memory_get_document`,
    `memory_list_documents` and `memory_delete_document`, under the new `documents`
    switch (`MEMVARA_FEATURE_DOCUMENTS=0` hides them). `MEMVARA_FEATURE_RETRIEVAL_CHUNKS=0`,
    or `Memvara(retrieval_chunks=False)`, stores each document as one chunk.
  - SQLite schema 14 adds the `documents` and `document_chunks` tables. See
    `docs/UPGRADING.md`.
- **Turn a document into text: `memvara.ingest.extract`.** It reads plain text, HTML, PDF,
  images, audio, video and URLs, and returns `Extracted(text, title, mime, pages)`. The
  signature is `extract(content=None, *, url=None, mime=None, llm=None, fetcher=None,
  allow_urls=True, allow_media=True)`. HTML is read with the standard library, dropping
  scripts, styles and navigation. PDF needs the new `ingest` extra (`pip install
  'memvara[ingest]'`, which installs `pypdf`) and keeps the text of each page. Images,
  audio and video need a model backend that implements the new `memvara.llm.Multimodal`
  protocol. A URL is fetched only over `http` or `https`, and is refused if its host
  resolves to any address that is not public, including after a redirect; at most 5
  redirects, 20 seconds and 10 MB. An IPv4 address behind the NAT64 prefixes
  `64:ff9b::/96` and `64:ff9b:1::/48` is unwrapped and checked, and an operator adds their
  own prefixes with `SafeFetcher(nat64_prefixes=...)` or the new `MEMVARA_NAT64_PREFIXES`
  setting. Every failure raises `IngestError` with a `code`, such as
  `media_unsupported`, `url_refused` or `no_text`. The document store will call this; on
  its own it stores nothing.
- **`Multimodal`, a protocol for backends that turn media into text**, with
  `describe_image(data, mime)` and `transcribe(data, mime)`. `AnthropicLLM` describes
  images and refuses audio and video. `OpenAILLM` describes images and transcribes audio,
  and the audio track of MP4, MPEG and WebM video, through a new `transcription_model`
  argument that defaults to `whisper-1`. Video frames are not sampled. A backend refuses a
  type it cannot read with `MediaUnsupported` before sending anything.
- **Two feature switches, `ingest_urls` and `ingest_media`.** `MEMVARA_FEATURE_INGEST_URLS=0`
  and `MEMVARA_FEATURE_INGEST_MEDIA=0` are now accepted by the MCP server and the plugin
  hooks. `extract` takes them as `allow_urls` and `allow_media`.
- **Metadata filters and a file-path filter on `search()` and `recall()`.** Both methods
  take `filters`, a mapping from a top-level key of a memory's `meta` to the value it
  must equal, where a list means any one of those values, and `filepath_prefix`, which
  keeps only memories that came from a document whose `filepath` starts with that text.
  They are on `Memvara`, `ScopedMemvara`, `AsyncMemvara`, `AsyncScopedMemvara`,
  `RemoteMemvara` and the hosted clients' scoped and async views.
  - **The filter runs in the store, before `k` is applied**, so a filtered search with
    `k=5` returns five matches whenever five exist, however many other rows would have
    ranked above them. `candidate_ids`, `lexical_search`, `vector_search`,
    `episode_candidate_ids`, `lexical_search_episodes`, `vector_search_episodes` and
    `episodes_near` on the `Store` protocol take a new keyword argument, `where`, a
    `memvara.filters.SearchFilter`. The graph leg does not run on a filtered search,
    because `Store.adjacent` takes no filter.
  - **What matches.** Every key must match. A string matches only the same string, case
    included; a number matches an equal number; `True` and `False` match only a boolean,
    never `1` or `0`; a stored list or object never matches. Each key is tested on its
    own, against the row's own `meta` and the `meta` of every document it came from, so
    different keys may be held by different sources: a document's chunks are its own
    text, and a claim came from a document when one of its sources is a chunk of it.
    SQLite tests a key with `json_type` and `json_extract`, or with a registered Python
    function on a build without its JSON functions; `bench/filters.py` measures both.
    `filepath_prefix` compares characters exactly, so `%` and `_` are ordinary characters
    and case matters; a row that came from no document never matches it.
  - **Refusals.** A key outside `[A-Za-z0-9_.-]{1,64}`, a value that is not a string,
    number or boolean or a non-empty list of them, or a `filepath_prefix` that is not a
    string raises `memvara.filters.FilterError`, a `ValueError`, before anything is
    read. Values are bound as parameters and
    never placed in SQL text.
  - **MCP.** `memory_search` and `memory_recall` take `filters` and `filepath_prefix`,
    checked by the tool schema. `memvara.server.validate` now understands a list of types,
    `pattern` and `propertyNames`.
  - **A switch, `metadata_filters`, on by default.** `MEMVARA_FEATURE_METADATA_FILTERS=0`,
    `Memvara(metadata_filters=False)` or `RemoteMemvara(metadata_filters=False)` refuses a
    call that passes either argument, with a message naming the switch; it is never
    answered unfiltered. An empty `filters` mapping is not refused. The plugin hooks
    accept the name.
  - **The hosted deployment does not accept the two fields yet.** `RemoteMemvara` sends
    them only when set, and a deployment that does not know them answers 422, which the
    client raises as `InvalidRequest`. Server-side support is tracked as stream P2-G of
    the phase 2 parity design.
- **A long turn can be extracted in pieces, switched off by default.**
  `WritePipeline(extraction_chunks=True)`, `Memvara(write_extraction_chunks=True)`, or
  `MEMVARA_FEATURE_EXTRACTION_CHUNKS=1` on the MCP server. A turn over 6,000 characters
  is cut at paragraph and sentence ends into pieces of at most 6,000 characters, and each
  piece is one extraction call, counted in `llm_calls`. Every claim still cites the whole
  episode. A fact stated in two pieces reaches the reconciler twice, exactly as it would
  if the turn had stated it twice, so it is stored once with both observations counted.
  If any piece's call fails, that turn keeps nothing from its other pieces and is
  deferred, so `reextract()` reads the whole turn again; the other turns in the batch keep
  their claims.
  This reverses a declined ROADMAP entry. It is off by default because its release bar,
  5 of 5 key facts with 0 duplicates on a long turn, has not been met: the one measured
  chunked run found 4 of 5. `extraction_chunks` is the first feature switch that is off by
  default, so `ServerConfig().features_off` is now `{"extraction_chunks"}` rather than
  empty, and `memory_stats` on a default server says `features switched off:
  extraction_chunks`. Each feature's default is recorded once, in
  `memvara.server.config.FEATURE_DEFAULTS`, and `FEATURES` and `FEATURES_OFF_BY_DEFAULT`
  are derived from it.
- **Four predicates in the `engineering` pack for what `/memvara:index` records about a
  repository.** `purpose` is single-valued, so a restated purpose ends the old one.
  `convention`, `entry_point` and `runs_with` are many-valued, because a repository
  follows several conventions, has several entry points and is run with several commands,
  and a second value is another true fact rather than a change. All four are slow to go
  stale, take a component as subject and a value as object, and are not graph relations.
  They join the `engineering` bucket of `profile()`. Before this they fell to the
  unregistered default, so a changed purpose was kept beside the old one.
- **End or retire every memory that matches a query, after seeing exactly which.**
  `Memvara.forget_matching(query, close=, k=20, reason=None, confirm=None)` without
  `confirm` changes nothing and returns a `ForgetPreview`: the matching claim ids with
  their text, and a confirmation token. The same call with `confirm=<token>` applies
  `close` to exactly the ids the token lists and returns a `ForgetResult`. The query is
  not run again, so a memory that started matching in between is not closed with the
  others. `close` has no default and takes `"ended"` or `"retired"`; erasure is not
  offered. The token is an HMAC-SHA256 over the sorted ids, the closure and an expiry ten
  minutes after the preview. It is refused with `ConfirmationRefused`, and nothing is
  applied, when it was not issued under this store's key or was altered, when it has
  expired, when it was issued for the other closure, or when any listed claim is no longer
  live or no longer visible. The key is `confirm_secret=` on `Memvara` and
  `MEMVARA_CONFIRM_SECRET` on a server, so several processes can share one; with neither,
  each process generates its own. On the MCP server this is two tools,
  `memory_end_matching` and `memory_forget_matching`, one per closure, for the reason
  `memory_end` and `memory_forget` are two tools. `RemoteMemvara.forget_matching` calls
  `POST /v1/forget-matching` and raises the same `ConfirmationRefused` for a 409.
- **A reason on every closure, and on a planned end.** `delete()`, `forget()` and
  `forget_matching()` take `reason=` (at most 500 characters), recorded on each closed
  claim's closure record in `meta["closure"]`. `remember(valid_to=..., until_reason=...)`
  records why a fact will stop being true. `history()` and `why()` return the claim with
  the reason on it, `types.closure_reasons()` reads it off, and `memory_history` and
  `memory_why` print it on a line of its own. The MCP tools take the same arguments:
  `memory_end(reason=)`, `memory_forget(reason=)` and `memory_remember(until_reason=)`.
  A blank reason is refused rather than stored.
- **`remember(replaces=<claim id>, reason=...)` ends one named value and records why.**
  It builds the new claim and hands it to `supersede()`, so the named claim is closed in
  the same transaction as the new one is written, `invalidated_by` links the old claim to
  the new one, and `why()` on the new claim lists it. This is how a caller replaces one
  value of a many-valued predicate, which an ordinary write leaves live beside the new
  value. `memory_remember` takes `replaces` and `reason`, and always ends the named value.
  `supersede()` and the remote clients' `supersede()` take `reason=` too.
- **Typed links between memories.** `Memvara.link(from_id, to_id, relation)` records that
  one memory adds detail to another (`"extends"`) or was inferred from another
  (`"derives"`), and `Memvara.links(claim_id)` lists every link that touches a claim, in
  either direction. `why()` returns them as `Provenance.links`, and `memory_why` prints
  each with the text at its far end. The new `memory_link` tool records one. Both ids must
  be visible to the caller, and a link whose far end the caller cannot see is left out of
  `links()`. Nothing in the engine writes a link on its own. The design for this feature
  had consolidation write a `derives` link from a merge survivor to each claim it absorbed;
  that relationship is a supersession, which `invalidated_by` already records and
  `why().superseded` reports, and consolidation creates no inferred claim for `derives` to
  describe, so it writes none. Erasing a claim, by `erase()` or `purge()`, removes its
  links in the same transaction, and `SQLiteStore.residue()` counts a fifth table, `claim_links`, so a proof
  of erasure sees a link left behind. `RemoteMemvara.link` and `.links` call
  `POST /v1/links` and `GET /v1/memories/{id}/links`.
- **SQLite schema version 13**, which adds the `claim_links` table. Nothing is backfilled;
  `docs/UPGRADING.md` says why and what an upgraded store starts with.
- **The local MCP server scopes memory to the repository it runs in.** A new
  `memvara.project.canonical_project(cwd)` turns a working directory into one project name:
  the `origin` remote normalised to `host/owner/repo`, read from the repository's common
  git directory so every worktree resolves like its main checkout, or
  `path:<16 hex characters>` of the main working tree's real path when there is no usable
  remote, or `None` outside a git repository. An `https` and an `ssh` remote for one
  repository give the same name. `ServerConfig` has a new `project` field, read from
  `MEMVARA_PROJECT` or derived from the server's working directory, and it is part of
  `scope_kwargs`, so a fact is filed under the repository it was learned in. A fact whose
  predicate is declared global, which includes the 23 built-in person facts such as
  `prefers`, is still written without a project and is recalled in every repository.
  `check_project()` is the validator the hosted deployment uses for the same names.
- **Inside a repository, its own value shadows the user-wide one.** A single-valued,
  project-relative fact written in a repository does not end the value written without a
  project, which still answers everywhere else. A present-tense read bound to that
  repository (`get_all`, `search`, `recall`, `standing`, `profile`, `since`) returns the
  repository's value and leaves the user-wide one out. Reads elsewhere, reads at another
  instant and many-valued predicates are unchanged. See `memvara/retrieve/shadow.py`.
- **`remember(..., project=...)` is refused.** `project` joins `RESERVED_META`, so it can
  no longer be stored as metadata on a claim filed without a project; the hosted clients'
  `remember()` and `supersede()` refuse it too. `Scope.contains()` now compares the project.
- **`Memvara.scope(project=...)`** binds a view to a project. `AsyncMemvara.scope`,
  `RemoteMemvara.scope` and `AsyncRemoteMemvara.scope` take the same argument, and the two
  hosted clients take `project=` in their constructors. Against a hosted deployment the
  project travels as the `Memvara-Project` header on every request; a client with no
  project sends no header.
- **`MEMVARA_FEATURE_<NAME>=0` switches a feature off.** Every feature is on by default.
  The names are `index_command`, `research_agent`, `project_scope`, `status_line`,
  `recall_mark`, `profile`, `forget_matching`, `end_reason` and `links`
  (`memvara.server.config.FEATURES`). In this release `PROJECT_SCOPE=0` stops the project
  being derived, `PROFILE=0` hides `memory_profile`, `FORGET_MATCHING=0` hides
  `memory_end_matching` and `memory_forget_matching`, `LINKS=0` hides `memory_link`, and
  `END_REASON=0` removes the `reason` and `until_reason` arguments from every tool (reasons
  already stored are still shown). The rest are accepted for the plugin. An unknown name, or a value that is not a
  boolean, stops the server at startup with a message naming the variable and the feature
  it probably meant.
  `MemvaraMCPServer(features_off=...)` is the same switch for a server built in Python,
  and `memory_stats` reports which features are off.
- **`Memvara.standing()`** returns every standing preference in a scope, in the order
  `memory_standing` uses: stated before inferred, then by confidence, then newest first.
  The local engine used to have no such method, so the MCP tool paged the whole scope and
  filtered it; both engines now answer the same call.
- **`Memvara.profile()` and the `memory_profile` tool** return standing preferences,
  memories that arrived since a given instant (seven days by default), search hits for an
  optional query, and memories grouped into named buckets, in one call. The default
  buckets are `decisions`, `engineering` and `events`, each holding the predicates of the
  shipped pack with that name; a caller's `buckets` replace them. A bucket predicate that
  nothing declares and no stored memory uses is ignored and listed in
  `Profile.warnings`. `RemoteMemvara.profile()` calls `POST /v1/profile`. `Profile` and
  `Row` are exported from `memvara`.

- **`demo/harness.py` can put a model behind an API in the reader's seat.** `--reader
  anthropic` and `--reader openai` answer every arm's questions in one process, with the
  model id, effort, output budget and thinking setting (Anthropic) or temperature and seed
  (OpenAI) pinned by flags and printed under the report's title, so a run can be repeated
  by somebody else. `--judge llm` grades with the reader's twin on the same provider. The
  report names the floor and the ceiling arm beside the memory arms, prices the run from
  the usage the provider reported, and counts truncated and refused answers apart from
  wrong ones; each per-question row carries the reader's `stop_reason`. The stub run's
  report is unchanged apart from a banner that had become false.
- **Hosted benchmark runs resume and run in parallel.** `--checkpoint PATH` appends every
  completed model call to a JSONL file as it completes, and a re-run with the same path
  replays those calls instead of paying for them again; `--concurrency N` issues N calls
  at once, with the results and the cost ledger assembled in question order, so the report
  is identical whatever N is. Both flags are shared by `bench/locomo.py`,
  `bench/longmemeval.py` and `demo/harness.py`, and every flag that pins a reader is now
  defined once, in `evalkit.add_reader_arguments`.
- **The demo has a second corpus size.** `--corpus-scale N` on `demo/harness.py` pads
  the authored history with generated support tickets (`demo/distractors.py`) that name
  no value a question is about, so the token argument — retrieval context flat in corpus
  length, transcript context linear — can be measured at two sizes rather than argued
  from one. At scale 10 the transcript arm's context is 9.4× larger and the three
  retrieval arms stay under their cap. Scale 1, the default, is the authored corpus
  untouched, and every generated turn is unique text so the memvara arms hold the same
  haystack as the transcript arm.

- **`demo/harness.py --memory hosted` runs the two memvara arms against a memvara-cloud
  project**, through the same client a customer uses, so the answer-quality run can
  measure the hosted service and not only the library. Every other arm is unchanged.
  `--hosted-credentials PATH` refuses the machine's default credentials file, any file
  holding the same key, and any file for the same project, because a run writes thousands
  of turns that nothing here can take back. A hosted project cannot be sent the support
  schema, so the arm closes single-valued slots itself, and `POST /v1/recall` has no time
  axis, so a dated question is read with `search(valid_at=)` and rendered by the library's
  own recall renderer. Both, and the fact that the built-in vocabulary files `plan` under
  `goal`, are printed above the report's tables. Scopes are written once per run, arm,
  corpus size and question instant and recorded in a manifest, so a repeat run with the
  same `--hosted-run-id` re-reads them instead of writing them again.
- **The report splits the trapped rate by which clock closed.** A table per arm and
  closure sits beside the per-kind one, and every row of the per-question JSONL carries
  `closure`. One trapped percentage merged "served a value that expired" with "served a
  value that was never true", which are opposite failures and the distinction the library
  is built on.
- **`--reader openai` reads from an OpenAI-compatible server of your own.** `--base-url`
  sends every request there, `--api-key-file PATH` reads the bearer key from a file at run
  time instead of `OPENAI_API_KEY`, and `--extra-body JSON` is merged into every request
  body, which is where llama.cpp reads `chat_template_kwargs`. Shared by
  `bench/locomo.py`, `bench/longmemeval.py` and `demo/harness.py`. The base URL and the
  extra body are printed under the report's title and keyed in the checkpoint, and an
  LLM judge spawned from the reader goes to the same server; the key is never printed,
  and a key file that is missing, empty or readable by other users is refused before
  anything is ingested. `--base-url` and the other two beside `--reader anthropic` are
  refused rather than ignored.
- **A `memvara` command: `memvara login`, `memvara logout` and `memvara whoami`.**
  `pip install 'memvara[cloud]'` then `memvara login` signs this machine in to a hosted
  deployment; `whoami` prints the project, the key's non-secret id, its privilege and its
  expiry, and never the key; `logout` deletes the credentials file and says the key stays
  valid until it is revoked in the console. `python3 -m memvara` runs the same command.
  All three take `--credentials PATH`, which is how one machine holds keys for two
  projects: the default `~/.memvara/credentials.json` is what `MEMVARA_MODE=cloud`,
  `Memvara.connect()` and the npm bridge read, so writing a second project's key there
  would move every one of them into that project. `memvara.remote.creds` gains
  `read_credentials_file(path)`, the one reader of that file's format.
- **Two other memory systems can be run as arms of the answer-quality demo.**
  `--arm-mem0` and `--arm-supermemory` add a competitor arm each (`demo/competitors.py`).
  Both are off by default and each is refused, while the arms are being built, if what it
  needs is missing, so neither can affect the offline run. mem0 needs only `pip install
  mem0ai`: the arm drives the real package with the oracle `bench/mem0_real.py` uses, so
  it is handed exactly the ground-truth facts the `memvara_structured` arm is handed and
  architecture is the only thing left to differ. Measured with mem0ai 2.1.0 over the
  fifteen questions that have a superseded value to be wrong with, mem0 asserts that value
  as a current fact in 13 of them and both memvara arms in none, which is where a value
  sits in a prompt rather than whether a reader was fooled by it. Supermemory needs an
  account: it refuses without a key, without a container tag of its own, and without the
  write and search paths, which have **no default** because the only Supermemory endpoint
  this repository has ever called is the importer's read, and one refusal names everything
  that is missing rather than one thing per run. The tag it is given is a prefix — the arm
  writes one container per question instant, because the harness does not ask questions in
  `asked_at` order and a shared container would let an April question read August turns.
  No Supermemory number is published anywhere here, because nobody has run it. The
  report's title now counts the arms that ran instead of always saying five.
- **The client hooks send the project they are working in.** `plugin/hooks/lib/project.py`
  works out the project from the repository's `origin` remote: `host/owner/repo`, the same
  for every clone and every worktree of one repository, or `path:` and 16 hex characters
  of a hash of the repository root, spelled the same way on Windows and POSIX, when there
  is no remote, or nothing outside a repository. The hosted client sends it as a
  `Memvara-Project` header on every call. The answer is cached for an hour, one small
  file per directory in `~/.memvara/.hooks/projects/`, because working it out costs one
  or two `git` processes and the recall hook runs on every prompt. A resident recall daemon now serves one project, so a daemon started in one repository
  never answers for another. The hooks cannot import the library, so this is a second copy
  of the library's own function; the normalisation rules both copies must agree on are in
  `plugin/hooks/lib/project_vectors.json`, including which names the server accepts: a
  remote that normalises to a name the server would refuse, such as one with a `..`
  segment, falls back to the path form in both copies. A server that does not read the
  header ignores it.
- **The hooks keep per-session counts for a status line.**
  `~/.memvara/.hooks/counts/<session>.json` holds how many memory lines the recall hook
  injected (`recalled`), how many read-only memory tools the model called (`searched`) and
  how many facts capture stored after a successful write (`captured`). Each update is a
  locked read-modify-write with an atomic rename, and the session-start hook removes files
  untouched for 14 days.
  `plugin/hooks/lib/counts.py` has `read(session_id)` for the status-line script, which
  ships in the plugin repository.
- **Every memory line the hooks inject starts with `⋈ `.** A memory the server renders as
  `- billing uses postgres` is injected as `⋈ - billing uses postgres`, by the recall hook,
  the session-start hook and the standing block. The recall hook's dedup hash is still
  taken over the line without the mark, so a session running across the upgrade does not
  have its memories injected a second time. Capture now drops every line that starts with
  the mark, wherever it appears in a transcript, so recalled memory is never extracted and
  stored again.
- **The optional hook features can be switched off.** `~/.memvara/settings.json` holds
  `project_scope`, `status_line` and `recall_mark` as `true` or `false`; a missing key
  means on. `MEMVARA_FEATURE_<NAME>=0` or `=1` overrides the file for one process. The
  hooks use the same feature names as the MCP server's `MEMVARA_FEATURE_*` switches.
- **The per-prompt recall hook rewrites its query only after setup has verified a key.**
  A local store whose model can chat rewrites every query by default, which on the recall
  hook would be one model call per prompt. The hook now asks for a plain read unless three
  things hold: the `query_rewrite` switch is on; `/memvara:setup verify-key` in the plugin
  made one test rewrite through the library and the model answered it; and the model
  configured now (`MEMVARA_LLM` and `MEMVARA_LLM_MODEL`, read from the environment and
  then from the client's MCP server block) is the one that was checked. The check is
  recorded in its own state file, `~/.memvara/.hooks/read_model.json`, with the outcome,
  the backend, the model and the time, written atomically under a lock. A record under
  `read_model` in `~/.memvara/settings.json`, where an earlier build of this change kept
  it, is read once and moved. `plugin/hooks/lib/read_model.py` has `check()` and `save()`,
  which setup calls, `allowed()`, which the hook calls, and
  `verified_for_current_config()`, which is `allowed()` without the switch. When a rewrite
  during a recall reports `key_rejected`, the plain read is served and the record is
  marked `key_rejected`, so a rotated or revoked key stops the rewrites after one prompt.
  The rewritten read asks the library for `with_ids=True` to see that outcome. A
  rewritten read gets at most
  `REWRITE_WAIT_SEC` (5 seconds) before the hook serves the plain read instead, because
  the model call's own deadline is 10 seconds and so is the hook's whole allowance; the
  hook starts a rewrite only when that much of its budget is left. A rewrite that fails or
  is refused serves the plain read, as the library already does. When a daemon was handed
  a rewrite and did not serve it in time, the fallback read is plain, so one prompt is
  never billed for two model calls. The daemon runs a rewritten read outside its lock, so
  a model call of up to 10 seconds does not keep another session's plain read waiting
  past its 2-second client timeout; plain reads stay serialised, because the hosted
  client holds one connection. The episode-widening retry is always plain, and the hook
  never asks for a summary.
- **The hooks' copy of the feature switches carries the library's defaults.**
  `plugin/hooks/lib/settings.FEATURE_DEFAULTS` is a copy of
  `memvara.server.config.FEATURE_DEFAULTS`, and a test compares the names, the order and
  the defaults. A missing switch now reads as its default, so `extraction_chunks` reads as
  off, as it does in the library. `settings.stored(key)` hands over an entry of the file
  that is not a switch, and `settings.reload()` makes the next read see the file as it is
  now, for `/memvara:setup`, which writes it and reports on it in one process.

### Changed

- **On the hosted service, one capture turn counts as one recall, however many searches it
  makes.** Agentic capture's hosted config now sends a `Memvara-Capture-Run` header with a
  new random id for each run, so the hosted service can tell which searches belong to one
  capture run and count them against the plan's allowance once. This takes effect once
  the hosted service supports the header, which is a separate change on the cloud side;
  until then each search, up to four per turn, counts as a recall. The id is never written
  to `capture.log`. A local store is unchanged.

- **The MCP server creates a new store encrypted.** The new `encryption` switch
  (`MEMVARA_FEATURE_ENCRYPTION`) is on by default. With it on, a new store needs
  `pip install 'memvara[encrypt]'`, and the server refuses to start without it rather than
  create the store unencrypted; the message names the extra and
  `MEMVARA_FEATURE_ENCRYPTION=0`. An existing store opens as whatever it already is, and an
  unencrypted one is reported by a warning at start and a `storage:` line in
  `memory_stats`. `memvara-mcp init` says when the extra is missing. The library's
  `Memvara(path)` is unchanged: encryption there is `encryption=True`.
- **The Docker image installs the `encrypt` extra and sets `HOME=/data`**, so a key the
  server generates is written to the volume beside the store rather than into the
  container, where it would be deleted with it. Passing `MEMVARA_DB_KEY` keeps the key
  off the volume.

- **`memvara login --project` accepts any spelling of a project id** that `uuid.UUID`
  reads (with or without hyphens, either case, in braces, or as `urn:uuid:`), and sends
  it as lower-case with hyphens.

- **`memory_stats` labels the scope line with its five parts**,
  `tenant/user/project/agent/session`. It said four while printing five.
- **The local MCP server lists `memory_profile`**, after `memory_standing`.
- **A `Memvara` whose `llm=` can chat now makes one model call on every `search()` and
  `recall()`**, to rewrite the query (see *Added*). Before this, a read called a model
  only with `ranked=True`. With the default `NullLLM` nothing changes: it cannot chat, so
  no read calls a model. To keep the old behaviour with an extraction model configured,
  pass `query_rewrite=False` to `Memvara(...)`, or set `MEMVARA_FEATURE_QUERY_REWRITE=0`
  on a server. `docs/INTERNALS.md` invariant 1 is rewritten to say this: deterministic
  stages (deduplication, contradiction resolution, ranking, decay, time travel) never call
  a model, and the read path calls one only through the named stages `ranked`,
  `query_rewrite` and `synthesis`, each with a recorded outcome and a model-free fallback.
  `forget_matching()`, `profile()` and `ask()` do not rewrite, so their results are
  unchanged.
- **The `memory_recall` tool description and the MCP server's instructions** no longer
  say that recall involves no model; they say it calls one only on a server that has one
  configured.
- **The hooks' hosted client always asks for a plain read.** A server that offers
  `query_rewrite` on `memory_recall` rewrites by default, with the organisation's own model
  key, which setup cannot check from the user's machine. The client now sends
  `query_rewrite: false` to such a server, and nothing to a server that does not offer the
  argument. Finding out costs one `tools/list` call per client, which a resident daemon
  pays once. A probe that fails is not kept, and the next call asks again; until one
  answers, the client sends `query_rewrite: false` anyway, and drops it only when the
  server's refusal names that argument, because a server that does not know it cannot
  rewrite. `HostedRecall.offers()` returns `True`, `False`, or `None` when the probe could
  not answer, and `accepts()` is `offers() is True`. The client also asks for its session
  once before the call rather than inside each retry, so an endpoint that cannot be
  reached is reported after one handshake instead of one per optional argument the
  retries drop.
- **The session-start hook and the daemon's warm-up read no longer pass `query_rewrite`
  to a library released before query rewrite.** Such a library raises `TypeError` on the
  unknown argument, which the session-start hook reported as a store it could not ask.
  The argument is now passed only to a `recall()` that takes it. `lib.fast.read_kinds`
  decides that once per store: the daemon when it starts, the in-process route when it
  opens its handle, and the session-start hook once.
- **The hooks read the client's MCP configuration once per process, through one rule.**
  `lib.ipc.client_env()` is the client's server block with this process's own variables
  winning, and the daemon's address, the store the hooks open and the rewrite decision all
  read it. `server_env()` keeps what it read for the rest of the process.
- **The recall hook opens the store once per prompt.** The episode-widening retry reuses
  the handle the first read opened, instead of opening a second one.

- **`supersede()` ends the old claim where the new one begins, and refuses a claim with
  nothing left to close.** With no `at`, `close="ended"` now closes the old claim at the new claim's
  `valid_from`, the instant the world changed; it used to close it at the new claim's
  `recorded_at`, which is wrong whenever a replayed value began before it was recorded.
  `close="retired"` still closes at `recorded_at`. An explicit `at` is unchanged. Naming a
  claim that is already retired, or ending one that is not live, now raises `ValueError`
  and writes nothing, where it used to add a second closure. Retiring a claim that has
  ended is still allowed, because that is a correction of a finished value. `docs/UPGRADING.md` says how to find affected callers.
- **The LongMemEval harness now hands each question's day to retrieval, so the temporal
  leg has an anchor to measure from.** `bench/longmemeval.py` passes the last second of
  the question's day as `valid_at` on both reads a question makes: the budgeted
  `recall()` the report charges and the deeper `search()` the recall curve is drawn from.
  Before this change the date went into the reader's prompt and nowhere else, so
  retrieval ran with the wall clock as its instant, every archived turn sat years outside
  the leg's thirty-day half-life, and the leg abstained on every one of the 500 questions;
  that abstention is now a counted number rather than an inference. The day rather than
  the clock time, because the `s` file dates 1,475 haystack sessions later on the
  question's day than the question itself, and 75 of them are evidence; the clock time
  would have made them unreachable by every leg. `valid_at` is also the world clock, so
  an anchored run also stops reading other questions' later sessions out of a shared
  store; `docs/BENCHMARKS.md` separates the two effects. `--no-anchor` withholds the date
  and reproduces every row published before this change. `--w-temporal` now reaches the
  store on every path of both runners; it was parsed by `bench/locomo.py` and by
  LongMemEval's answer path and applied by neither. LOCOMO questions carry no date, so
  that runner has no anchor to pass and says so in its report. The library is unchanged;
  `w_temporal` still ships at `0.0`.

- **`memvara-mcp login` no longer requires `--project`, and refuses a project name.** The
  hosted console's authorize route takes a project id or no project at all, because it
  has no session to resolve a name against, and it answered `--project NAME` — the
  spelling this command's usage printed — with 400 `bad_request`. With no `--project` the
  person approving the sign-in in the browser chooses from the projects they hold. A value
  that is not a project id is refused before a browser opens. Messages from the flow now
  name whichever command was typed, `memvara login` or `memvara-mcp login`.

### Fixed

- **The recall hook says when a paid plan's daily recall allowance is used up.** On a
  paid plan the hosted service meters recalls per day, and it refuses a recall over that
  allowance with HTTP 429 and code `rate_limited`, which is the same status and code as a
  plain rate limit. The hook read only the code, so the banner said
  "⋈ Memvara · recall failed". It now reads the refusal's `detail.reason`
  (`over_period_allowance`) and says "today's recall allowance is used up", followed by
  "resets in 3 h 30 min" from the `Retry-After` header, or by "resets at 00:00 UTC" from
  `detail.resets_at` when the header is missing. A plain rate limit, a server error and a
  timeout are still reported as "recall failed". The monthly allowance on Free, which the
  service refuses with 402 `quota_exhausted`, keeps its message.
- **A hosted recall is sent once, not up to three times.** When a recall failed, the
  hooks' hosted client sent it again without `min_score`, and then again without
  `include_episodes`, whatever the failure was. The hosted service counts every recall it
  answers against the plan's allowance, including one it refused because of an argument,
  so on a server that does not take `include_episodes` the wider second recall the hook
  makes on a thin prompt cost three recalls, and the whole prompt four. The client now
  checks each optional argument against the server's `tools/list` schema, which it already
  fetched for `query_rewrite`, and leaves off any argument the server does not declare. A 429, a 402, a server error and a timeout are
  never sent again, because none of them is about an argument. Resending without an
  argument is now only the fallback for a client whose `tools/list` request failed, and
  only after the tool itself refused the call. Against `app.memvara.dev` today no argument
  is refused: its schema declares `min_score` and `include_episodes`, and `query_rewrite`,
  which it does not declare, is not sent. The resends there came from refusals such as a
  spent allowance, and each one was logged as "hosted rejected min_score" although the
  server had not rejected it.
- **The test suite no longer writes into the real `~/.memvara/.hooks/recall.log`.** The
  hooks' `lib.ipc` reads the home directory once, when it is imported, and hook test files
  import it before any fixture runs, so every test that logged wrote into the developer's
  own log. The hosted client's tests left "hosted rejected min_score" lines there, three
  at a time. `tests/conftest.py` now points `lib.ipc._HOME` at a temporary directory for
  every test.
- **An encrypted store on Windows no longer refuses to open about once in 256 reopens.**
  The store opened its vector file (`<db>.vecs`) with `os.open` and no `os.O_BINARY`, so
  Windows opened it in text mode. In that mode, the C runtime deletes a final 0x1A byte
  from a file opened for reading and writing. The encrypted file ends in 0x1A whenever the
  last record's authentication tag does, so the reopen cut one byte and the store raised
  `EncryptionError` saying the last record "ends before it". The file is now opened in
  binary mode. A store that already failed this way can be fixed by deleting `<db>.vecs`;
  the store rebuilds it from the database on its next open. An unencrypted vector file on
  Windows could lose its last byte the same way. That byte is the top byte of the last
  float in the file, and a float whose top byte is 0x1A is smaller than 1e-21, so the
  change to search results was negligible; it is fixed too. Linux and macOS were not
  affected.
- **The plugin's capture hook can write to a local store again.** It passed a fact's
  memory type to the library as a string, and the library takes the `MemoryType` enum, so
  every fact the hook wrote to a local store failed with `AttributeError: 'str' object has
  no attribute 'value'` and was logged under `failed=` in `capture.log`. The hook now
  passes the enum to a local store and the name to the hosted server.

- **A hosted client bound to a project refuses to purge.** `RemoteMemvara.purge()` and
  `AsyncRemoteMemvara.purge()`, and their scoped views, sent `POST /v1/erasures` with the
  user, agent and session only. From a client bound to one project that would have erased
  the user's memory in every project. They now raise `ValueError` and send nothing, for the
  reason `RemoteStore.purge()` already gave: the erasure route has no project field yet.
  A client with no project bound purges as before.
- **The hosted clients raise what the local engine raises for a refused replacement.**
  `remember(replaces=...)` and `supersede()` on `RemoteMemvara` and `AsyncRemoteMemvara`
  now raise `KeyError` when the deployment answers 404 for the named claim and
  `ValueError` when it answers 409, as `Memvara` does, so `memory_remember` gives its own
  "Nothing written" message against a hosted deployment instead of a transport error.
  `link()` refuses a claim linked to itself before sending anything, as `Memvara.link`
  does, and `profile()` refuses `k` below 1, as `Memvara.profile` does.
- **Replaying a supersession is idempotent.** `Memvara.supersede()` on a claim already
  closed the same way, by a claim holding the same value, from the same `valid_from` and in
  the same project, writes nothing and returns a receipt naming that successor under
  `reinforced`, with no salience change. `remember(replaces=...)` and the
  `memory_remember` tool go through `supersede()`, so they behave the same way: a replayed
  replacement is reported as already known instead of refused. A supersession that
  conflicts with the recorded one, including the same value from another date or in
  another project, is still refused with `ValueError`.
- **The customer tool reference lists every tool.** It was missing `memory_end_matching`,
  `memory_forget_matching` and `memory_link`, and three customer pages stated an old tool
  count. The pages no longer state a count, and a test holds the reference table to the
  server's tool list.
- **Erasing a claim before the process has searched now blanks its vector on disk.**
  `erase_claim()` and `purge()` blanked a row of the vector file only through the map
  from ids to rows, and that map is loaded on the first search. A process that opened a
  store and erased something before searching left the vector in `<db>.vecs`, where the
  erased text can be recovered from it by inversion. The row now comes from the database.
- **`docs/DEPLOY.md` said a store without its `.vecs` file loses its vectors.** It does
  not: the database holds every vector and the file is rebuilt from it on the next open.
  What a bind mount of the database file alone loses is the `-wal`.
- **`profile()` on Python 3.10 reports its default buckets as unavailable.** They are
  read from the shipped predicate packs, which need `tomllib`, and 3.10 has none. A line
  reader that supplied the names there was added and is now withdrawn, because it
  contradicted a recorded decision: `schema._toml_reader` refuses a second reader or a
  `tomli` fallback, since refusing one optional feature on one interpreter is the smaller
  loss than a second parser to keep in step. On 3.10 each default bucket is listed in
  `Profile.warnings`, and every other section of the profile is unaffected. Caller
  buckets that name registered or stored predicates never read the packs, so they carry
  no such warning.
- **A purge bound to a project erases only that project.** `Memvara.scope(project=...)
  .purge()` and `.reset()` used to erase the user's memory in every repository. What was
  written without a project is user-wide and is kept. A purge with no project still
  takes every project. `RemoteStore.purge()` refuses a project scope, because the hosted
  erasure route cannot express one.
- **Read-side shadowing asks the store once per read.** It now runs after the cheap
  search filters and looks every candidate slot up in one `Store.occupied_slots` query,
  a new optional store method. A store without it falls back to one `count_competing`
  per slot, and a store with neither returns the read unshadowed instead of raising.
- **The MCP server reads `~/.memvara/credentials.json` with the same reader as `memvara
  whoami`**, which strips surrounding whitespace from the key, so the two cannot disagree
  about one file.
- **A project name ending in a newline is refused.** `check_project()` anchored its
  patterns with `$`, which also matches before a final newline.
- **The plugin recall benchmark's `seed` and `calibrate` never scope their store to a
  repository.** They build a server config, which now derives a project from the working
  directory; they switch that off and ignore `MEMVARA_PROJECT`.
- **The `path:` project name is the same on Windows as on other systems.** The main
  working tree's path is hashed in one spelling: forward slashes, a lower-case drive
  letter, no trailing slash. Before, a Windows path was hashed with backslashes, so the
  name differed from the plugin hooks' copy. The shared vectors file gains Windows roots.

- **Two prompts in one session no longer drop each other's dedup record.** The recall
  hook's per-session state file was rewritten whole, without a lock, so a prompt answered at
  the same moment as another could remove the hashes the other had just added, and those
  memories were injected again on the next turn. The file is now updated under a lock,
  hashes already in it are kept, and the write is atomic.
- **The memory-research tools no longer stop at a permission prompt.** The pre-tool hook
  approves every read-only memory tool without asking, and its list was missing
  `memory_standing` and `memory_ask`. Both are on it now, with `memory_profile` for when
  the server ships it.
- **The session-start binding line names all five parts of the scope.** It read
  `(tenant/user/agent/session)` over a five-part key, so every name after `user` was
  attached to the wrong part. It now reads `(tenant/user/project/agent/session)`.
- **The hosted demo no longer refuses a credential because its project has the same name
  as this machine's project.** `demo/hosted.py` refused a `--hosted-credentials` file
  whose `project` field matched the one in `~/.memvara/credentials.json`, on the grounds
  that a second key for the same project reaches the same store. But the field is the
  project's name, and two tenants can each have a project with the same name, so a
  dedicated demo project that happened to share a name with the user's own project was
  refused and the demo could not run. When the two names match, the demo now asks the
  server which tenant each key reaches, with the same `GET /v1/whoami` request that
  `memvara whoami` makes, and refuses only if both keys reach the same tenant. If either
  lookup fails, for example because a key is refused or the server cannot be reached,
  the credential is still refused, and the message says to run `memvara whoami
  --credentials PATH` on each file. The refusals of the default file itself and of a
  copied key are unchanged. The demo and `memvara whoami` now read the tenant with the
  same function, `memvara.remote.api.tenant_of`, and describe a `RemoteError` with the
  same method, `RemoteError.describe()`. `memvara whoami` prints what it printed before,
  except that a server reply whose tenant is an empty string or not a string now prints
  `None` on the tenant line.
- **A question that says one relation two ways is a lookup again, and the intent gate
  sees the vocabulary a registry holds right now.** The gate counts the distinct
  predicates a question names, and two is a chain that opens the graph leg. It counted
  each word on its own, and a word that answers to two predicates once the prepositions
  are dropped — `work` is the content of both `works_at` and `job_title`'s alias
  `works_as` — could add a second name from one relation: "what company does Ada work at"
  read as a chain and opened the walk on the plainest lookup there is. The count is now
  the fewest predicates one greedy pass needs to account for everything the question
  said; "who founded the
  company that Ada works at" still names `works_at` and `founded_by`. `predicate_refs`
  also stops memoising a registry's phrases. The memo was keyed on the registry's `id()`
  and its `learned_count`, which `register()` and `learn_alias()` do not move and which a
  registry created after another was garbage-collected can repeat, so a fresh registry
  could answer with a dead one's vocabulary. Both changes are visible only on a read with
  `w_graph > 0` against a declared vocabulary; `docs/UPGRADING.md` has the direction.

- **`bench/multihop.py` and `bench/twowiki.py` declare their corpus's relations, so the
  graph benchmarks measure the graph leg again.** Since 0.12 only a declared relation
  carries an edge. Neither harness declared one, so both measured a store with no edges:
  every traversal column read 0.0%, `+graph` equalled `search` in every row, and
  the footnote explained the number as the gate's cost. `bench/multihop.py` builds its
  registry in `vocabulary()`, `bench/twowiki.py` loads `bench/packs/twowiki.toml`, and
  `tests/test_predicate_packs.py` pins both. Re-measured on 2026-09-13 at k=12: the leg
  takes `bench/multihop.py` from 2.9% to 20.0% with the gate on and to 20.0% with it off,
  where the published table said 6.4% against 20.0%. The last gated family, "who founded
  the company that X works at", was closed by #150's stemming, and the roadmap paragraph
  that said a stemmer would close it now says that it did. On `bench/twowiki.py` chained
  questions go from 28.2% to 48.3% with the gate on (43.8% published) and to 67.3% with
  it off (72.3% published). The ungated arm reaches less because the four date relations
  are values now, which removes the year-hub join decision 3 exists to prevent, and the
  gated arm reaches more because the declared vocabulary is visible to the classifier.
  `docs/BENCHMARKS.md` carries every cell. `bench/anchoring.py` ingests through the same
  path, so its three `anchored + graph leg` rows were re-measured on the same day and
  moved by about a point, to 55.0, 54.8 and 55.0; the other six rows did not move.

- **`claude-sonnet-5` is priced at $2 / $10 per million tokens in `bench/evalkit.py`'s
  price table**, not $3 / $15. The rise announced for 1 September 2026 was cancelled and
  the launch price is the standard one, so a cost printed for a Sonnet 5 run was half
  again too high.
- **`--judge-model` builds the judge from the reader** — the same provider, effort,
  output budget and thinking setting with only the model swapped — instead of a bare
  Anthropic reader carrying the effort alone, and it now works with `--reader openai`,
  where the flag used to be accepted and ignored. See `docs/UPGRADING.md`.
- **A checkpoint charges an identical call once, even when two threads ask at the same
  moment.** Looking the key up and deciding to pay were two steps with nothing between
  them, so under `--concurrency N` two threads putting the byte-identical prompt both
  missed and both paid. That is not a corner case: two arms that answered a question the
  same way produce the same grading call. One caller now claims the call and the others
  wait for its result, and a call that raises gives the claim up rather than stranding
  them.
- **A checkpointed run stores its judge's calls when the reader is the stub or a file.**
  `--reader stub --judge llm --checkpoint PATH` wrote none of the grading calls, so a
  resumed run paid for every one of them again — and with a stub reader the judge is the
  only thing the run pays for. The judge built beside such a reader now shares the run's
  checkpoint, and a stub run prints the checkpoint note it had been leaving out, which is
  what makes a rehearsal of the checkpoint checkable.
- **`--reader file --judge llm` can grade with an OpenAI-compatible server of your own.**
  The judge was built on Anthropic whatever the command line said, so passing
  `--base-url`, `--api-key-file` or `--extra-body` beside it was refused outright — and a
  blinded round trip answered by hand and graded by a server you already run is the one
  judged configuration available without a paid key. The judge's provider now follows
  those flags.

## [0.14.0] — 2026-09-14

### Added

- **`WritePipeline(closed_vocabulary=True)`, `Memvara(write_closed_vocabulary=True)`,
  `MEMVARA_CLOSED_VOCABULARY=1`.** A model-proposed claim whose predicate the registry does
  not know is refused, counted on the new `WriteReceipt.unregistered`, and costs no model
  call to learn the predicate; the `memory_add` receipt says how many were refused and
  names `MEMVARA_PREDICATES` as the way to declare one. Off by default. A declared alias (`employer` for `works_at`)
  still passes; only a spelling nothing declared is refused. `remember()` and the fast path
  never reach the check. The reason is measured: a worker whose prompt let the model "name
  the relation yourself" wrote 2,555 claims from a 27B model in one afternoon under about a
  hundred invented predicates (`build_commit`, `test_count`, `build_duration`), every one
  unregistered and so multi-valued and retiring nothing, and a short query about a
  repository's CI then returned five commit hashes ahead of the note saying the workflows
  were disabled. Under `MEMVARA_MODE=cloud` the variable is refused, like the other
  server-side settings: the deployment's own worker decides.

### Changed

- **`memory_standing` puts every stated row before every derived row.** The order is now
  stated-or-derived (`core.is_derived`, the same rule the ` inferred` marker uses), then
  confidence, then recency, then id. It was confidence first, and confidence is the
  writer's opinion of itself: one production extractor wrote every paraphrase it derived at
  0.84 to 1.00 while the capture hook wrote the user's own sentence at 0.70, so seven
  machine restatements of one rule opened every session above the sentence the user typed,
  and the session-start budget cut off below them. The plugin's session-start block sorts
  the same way (`plugin/hooks/lib/standing.py`).
- **A subject spelled `project:<key>` may stay `procedural`.** The 0.13.0 rule that
  `procedural` is for the subject `user` gains one exemption, `types.PROJECT_SUBJECT_TYPE`,
  read through `Claim.subject_type` like every typed entity (the namespace folds case;
  prose with a space after the colon or a `//` scheme is not a type): a preference scoped to one checkout is still how the user
  wants work done, there, and the plugin's session-start block already reads
  `project:<cwd>` beside `user`. Without it every project-scoped rule had to be filed under
  `user`, and on one store forty rules for a single skill in a single repository opened
  every session in every other repository. A bare repository name is not the prefix and is
  still filed as `semantic`. The `memory_remember` description and the receipt note say so.

## [0.13.0] — 2026-09-12

### Changed

- **`procedural` is for the subject `user` and nothing else.** A claim about any other
  subject that arrives as `procedural` — from `remember(memory_type=...)`, from a model
  reading a transcript, or from a predicate declared `procedural` because it is usually
  about the user (`prefers_tool`, `never_do`) — is filed as `semantic`, and the receipt
  carries a `Retype` with `reason="subject"` saying so. A claim already on record with
  such a filing is moved the next time the same triple is seen, whether or not the write
  asserts a type. `procedural` is what `memory_standing` returns and what clients inject
  at the top of every session; on one production store 113 of 287 standing claims were
  about a repository, a service or a file, and every session opened with them. The rule
  is in `Reconciler.file_by_subject`, on the one path every write takes, so no prompt
  has to carry it. Asserting `procedural` for such a subject on a known claim is not a
  re-filing; it is filed where the rule puts it and nothing is reported. A verbatim note
  (on the `note` predicate: the mem0-compatible `infer=False` path and the importer) is
  exempt: it is the owner's own text typed as procedural, not a claim about a thing.

## [0.12.0] — 2026-09-12

### Fixed

- **The three shipped predicate packs now declare what their objects are, so a deployment
  that loads one has a graph again.** `engineering`, `events` and `decisions` declared none
  of the fields `PredicateSpec` gained in 0.12's graph work, and an undeclared predicate
  classifies its object as a value — so every claim they wrote carried no edge,
  `connectivity()` reported zero joinable claims and `paths_between()` returned nothing.
  The classification rule is deliberate and unchanged: connectivity is something a
  vocabulary asks for, never something a string collision supplies. What was missing is
  that no shipped vocabulary asked.

  Five predicates in `engineering` declare `graph = true` — `depends_on`, `blocked_by`,
  `deploys_to`, `current_host` and `owner` — because their objects are things the store
  then holds other facts about. Three in `events` do: `visited`, `met` and `attended`. The
  rest declare an explicit `object_type`, most of them `value`, which classifies the same
  way the default did but now says why. `bought`, `watched` and `read` declare entity
  objects and leave `graph` false on purpose: nothing in that vocabulary makes a product or
  a book the subject of anything, so a walk crossing them would arrive with no onward edge.

  Measured on a store loading `engineering`: three writes give one joinable claim and the
  two-hop path `memvara_cloud -depends_on-> postgres -current_host-> db.internal`. The same
  three writes with the builtins alone still give zero, which is the rule holding.

### Added

- **`MEMVARA_LLM_TIMEOUT` and `OpenAILLM(timeout=...)` set how long one extraction may
  take.** Unset keeps the OpenAI SDK's default of 600 seconds, so nothing changes for a
  deployment that does not set it. There was no seam for this before: raising the timeout
  meant building the `openai.OpenAI` client yourself and injecting it, which is what
  `bench/extract_cost.py` does and says so in a comment. The value is sent on the request
  rather than set on the client, so it applies to an injected client too, and `chat()`
  keeps its own per-call timeout — `memvara.select` measures its budget in seconds and must
  not inherit an extraction's.

  **This came out of a wedged production queue.** On a four-core self-hosted phi-4-mini
  generating about 5 tokens a second, turns of around 10,000 characters took longer than
  600 seconds, so every extraction call was cancelled mid-generation after more than 3,200
  tokens. Nothing recorded the failure, so the next pass chose the same turn — five days,
  2,066 turns waiting behind one, and every signal except queue depth looking healthy.

  **The right value runs both ways.** The same worker against a 27-billion-parameter model
  on a GPU over a local network answers that turn in 13.7 seconds, where a long timeout is
  a long wait on a connection that has already died. `docs/DEPLOY.md` carries the
  arithmetic for picking one, and the reminder that raising it rescues no turn the model
  cannot finish — that belongs to whatever owns the queue.

- **An entity can say what kind of thing it is, and two kinds with one name stay apart.**
  A subject or object may carry a `type:` namespace — `company:apple`, `software:postgresql`,
  `project:github.com/you/repo` — and the namespace is part of the entity's identity. So
  `company:apple` and `fruit:apple` are two entities, neither is the bare `apple`, and a
  fact about one never retires a fact about the other. `claims` gains `subject_type` and
  `object_type` columns holding the namespace of each end, so that "claims whose subject is
  a company" is an indexable question.

  **The namespace stays inside the key rather than moving to a column beside it**, which
  revises the design's earlier plan rather than implementing it. Splitting it out was
  implemented and measured: `company:apple` and `fruit:apple` both fold to `apple`, and
  graph traversal joins on the key, so a walk crossed from a company to a fruit — the exact
  confusion the namespace exists to prevent. Keeping them apart afterwards would mean
  comparing a type at every join, which changes the walker's node identity and the signature
  of `Store.adjacent`, a published protocol method other stores implement. Keeping the
  namespace in the key is two keys instead, with nothing else to change.

  The earlier reasoning against a prefix was that it would make `entity_key` structural and
  cost that function its guarantee: a pure, total fold that gives any novel entity a correct
  stable identity with no model call. Nothing here touches `entity_key`. `typed_entity_key`
  is a thin layer above it, and splitting a namespace off and putting it back is itself pure
  and total, so the guarantee is intact. An identity that packs two things into one string
  and is taken apart by a pure function is the shape `entity_id` already uses for the owner.

  Two consequences worth knowing. Stripping a corporate form — the one fold here that merges
  two names with no evidence behind it — is now confined to one namespace, so `company:Apple
  Inc.` and `company:apple` are one entity while `company:apple` and `fruit:apple` can never
  reach each other. And an alias that would merge across namespaces is refused with an
  error rather than performed, because an alias says two spellings name one entity and one
  entity has one type.

  Ordinary text containing a colon is not a namespace, and is refused by a rule rather than
  by a list of known schemes: `https://memvara.dev` by the two slashes after the colon,
  `Note: call Bob back` by the space after it, and `09:30` by a namespace having to begin
  with a letter.

- **A claim can belong to a repository, and most facts then stay in it.** `Scope` gains a
  fifth element, `project`, holding a `host/owner/repo` identity. Pass it once, at
  construction: `Memvara(project="github.com/you/repo")`. Two repositories that both record
  `postgresql version` now hold two separate facts instead of one that keeps overwriting
  itself, because the project is mixed into the slot key.

  **It is mixed into `fact_key_for()` and deliberately not into `owner_key()`**, although
  `owner_key()` is what the slot key used to be built from. `owner_key()` also scopes entity
  identity, so putting the project there would make `software:postgresql` in one repository a
  different entity from the same software in another, and cross-project graph traversal is the
  thing the design exists to keep. Slots partition by project; entities do not.

  **Not every fact should partition.** A preference should follow you between repositories, so
  `PredicateSpec` gains `project_scoped`, and a predicate declared `project_scoped = false` has
  its claims written with the project cleared — one slot for the whole store, visible from
  inside every project because visibility widens upward. All 23 builtin predicates are declared
  global, so nothing about a personal assistant's memory changes. An undeclared predicate
  partitions, which is the safe direction: two facts where one would do costs a duplicate a
  later declaration can merge, while one fact where two were needed has already destroyed the
  distinction.

  In the visibility hierarchy the project sits below the user and above the agent, so
  `ancestors()` widens from a project to that user's project-less claims and never sideways
  into a sibling project. `Scope.key()` now percent-escapes each component before joining,
  because a `host/owner/repo` project contains the separator and without escaping
  `Scope(user="alice", project="gh/o/a")` and `Scope(user="alice/gh", project="o/a")` produced
  one key — and `sees()` compares keys, so one user's scope would have seen another's.

  Reads are filtered by the project too. `Scope.key()` counted it from the moment the field
  existed, and `sees()` authorizes an id-addressed read by comparing keys, so `get()` refused a
  foreign project's claim while `get_all()` on the same handle returned it. The scope clause
  every enumerating read shares now compares the project as well, which is what makes the two
  agree again.

  `SCHEMA_VERSION` moves from 11 to 12. It adds a nullable `project` column to `claims` and to
  `episodes` — an episode is scoped too, and without the column a turn recorded in one
  repository stays readable from every other. It also adds the two namespace columns
  described above, re-folds `subject_key` and `object_key` because the fold changed, and
  rehashes `value_key` alongside `fact_key` because both read those keys. All of it is one
  migration on purpose: doing it in two would rewrite every row twice. This is the one
  migration in this release that rewrites
  existing rows rather than adding a nullable column: every `fact_key` in `claims` is rehashed
  in place, in SQL, because the hash now takes a fifth input. Rows written before the upgrade
  have no project, so their keys change value but not meaning, and claims that shared a slot
  before still share one after.

- **A claim's object records whether it names a thing or holds a scalar.** `ObjectKind` is
  `ENTITY` or `VALUE`, decided at write time from the predicate's declared `object_type`,
  and only an entity object can be one end of a graph edge. `memvara version 17` therefore
  stops connecting to every other claim about the string `17`. `SCHEMA_VERSION` moves from
  10 to 11 for the nullable column.

  `None` is a third state, and it is what makes the upgrade safe: it means the claim was
  written before this rule existed, and both the SQL gate and the graph walker admit it, so
  an upgrade does not switch off a graph that was working the day before. Nothing backfills
  it and nothing could — the kind comes from the predicate's declared `object_type`, and
  which vocabulary a deployment loads is environment rather than data, so a backfill would
  make two machines disagree about what one file says.

- **`bench/predicate_audit.py` and `bench/packs/twowiki.toml`.** The audit reports which of a
  corpus's relations a vocabulary declares, splitting them three ways: entity-valued,
  declared-as-value, and undeclared. The first two both carry no graph edge and only the
  third is a gap, so reporting them together would hide the only number that is actionable.
  Measured against 2WikiMultihopQA, the 23 builtins declare none of its 34 Wikidata
  relations, so under the classification rule above every one of its 31,120 evidence triples
  becomes value-valued and the corpus goes from 40.6% joinable to zero. The pack closes that
  to no gap and 68.3% of triples able to carry an edge; the remaining third is four date
  relations that are values on purpose. Neither file ships in the wheel — a vocabulary about
  Wikidata biography belongs to the benchmark, not to a user's store.

- **A predicate can declare its graph behaviour.** `PredicateSpec` gains six
  declaration-only fields — `subject_type`, `object_type`, `graph`, `inverse`,
  `inverse_cardinality` and `traversal_cost` — and a TOML vocabulary can set all of them.
  `PredicateSpec.objects_are_entities` reads `object_type` to say whether a predicate's
  objects name things or are scalars, and it is False for any predicate nobody has
  declared. That default is the classification rule rather than an empty value: a value
  wrongly treated as an entity creates false joins that degrade retrieval invisibly, while
  an entity wrongly treated as a value costs a join that a later declaration recovers.
  Connectivity is therefore opt-in. The reserved object type `value` names a scalar, and a
  declaration mixing it with an entity type resolves to a value, because such a predicate
  cannot decide per claim.

  `inverse_cardinality` is declared beside `inverse` rather than inferred, because the two
  sides are not symmetric — `owned_by` holds one value and `owns` holds many — and a walk
  that assumed the forward cardinality would treat several true facts as competing answers
  to one question and end all but the last.

  `object_type` and `graph` are both consumed by the object-kind classification above: a
  claim can be one end of a graph edge only when its predicate declares entity objects
  *and* declares the relation walkable. The other four are declared and not yet read.
  They exist now so that a vocabulary written today does not have to be rewritten when
  traversal weighting and inverse walking arrive. `SCHEMA_VERSION` moves from 9 to 10 to persist them:
  `put_spec` stores whatever spec it is handed, a *declared* predicate reaches it whenever
  an alias is learned for one, and rehydration only protects a declared spec from a
  persisted *learned* one. Without the columns, a graph declaration would be dropped on
  that write and the next start would rehydrate the predicate as non-traversable — a store
  that quietly stops walking edges it walked yesterday. Nothing is backfilled, because
  these are declared rather than derived and no function of the existing columns could
  fill them.

### Changed

- **A predicate vocabulary with an unrecognised key is now refused rather than ignored.**
  A pack is read once, at startup, by nobody, so a key nothing reads is a declaration that
  silently does nothing — `graph_traversable = true` instead of `graph = true` would leave
  the predicate non-traversable, the store with no edges, and nothing anywhere saying why.
  The same reasoning refuses `graph = true` without an `object_type` or with a `value`
  object type, a `traversal_cost` at or below zero, an `inverse` without its cardinality,
  and a bare string where a list of strings belongs. Every shipped pack still loads, and
  every new key is optional. If one of your vocabularies carries an extra key as a note to
  a reader, move it to a `#` comment.

### Fixed

- **A model that hits its token limit mid-answer now fails the write instead of silently
  extracting nothing.** `OpenAILLM` and `AnthropicLLM` read the provider's own reason for
  stopping — `finish_reason == "length"` and `stop_reason == "max_tokens"` — and raise
  `memvara.llm.TruncatedResponse`. Neither backend read that field before, and the
  consequence was invisible: constrained decoding ends a cut-off response in the middle of
  an object, `parse_json_object` cannot read that and returns `{}`, and `{}` shapes to an
  empty claim list. The receipt for a truncated answer was therefore identical to the
  receipt for a turn that genuinely held no facts — `unextracted=1`, `deferred=False` — so
  nothing told a worker the turn still needed extracting and it was never tried again.
  Raising puts the call on `WritePipeline`'s existing failure path, which sets `deferred`
  as well, and the tokens the truncated call burned are still reported because the usage is
  recorded before the check.

  `import_mem0(..., extract=True)` gained the same guard `WritePipeline` already had, and
  `ImportReceipt` gained an `unextracted` field to report it. A chunk whose extraction call
  fails is counted there and the import continues; before, any failure on that path — a
  provider timeout as much as a truncation — ended the import part-way through a history
  and returned no receipt at all.

  This was reachable at the shipped default. `max_tokens` is 8,192 and a measured
  extraction on a 4-core box generated 7,197 tokens from a 900-character turn — 88% of the
  budget — when the claims array was left unbounded. Setting `MEMVARA_LLM_MAX_CLAIMS` is
  still the way to stop a runaway; this change is what makes one visible when it happens
  anyway. A reason the check cannot read — absent, `None`, or a word a provider adds later
  — is not treated as a truncation, which keeps an unfamiliar value from turning a working
  extraction into a failed write.

### Added

- **`MEMVARA_ANCHORED` and `MEMVARA_READ_W_GRAPH` let a deployment choose how the server
  reads.** Both were constructor arguments and neither could be set from an environment
  block, so every MCP deployment ran one configuration and had no way to change it.

  `MEMVARA_ANCHORED=1` makes `anchored` true by default on `memory_recall`,
  `memory_search` and `memory_ask`. A question about an entity the store has never heard
  of then returns nothing, instead of the nearest memory about somebody else at a relevance
  that looks like any other match. Each call can still pass `anchored` itself, either way,
  and a server with the setting on offers a tool description that says the default is true
  — the description is what a model reads before it decides what to pass, so it cannot be
  left saying the opposite of what will happen.

  `MEMVARA_READ_W_GRAPH` is the weight on the graph leg of retrieval, which walks out of
  the entities the vector and lexical legs just named. A finite number of zero or more;
  `nan`, `inf`, a negative number, and a value spelled in non-ASCII digits are refused at
  startup rather than clamped. Under `MEMVARA_MODE=cloud` it is refused outright, like the
  extraction settings, because retrieval runs inside the deployment and a setting that is
  read and never used tells an operator something false in silence.

  Both ship off, which is the configuration every deployment has been running. Measured
  together on the Agent Memory Benchmark they take the overall score from 92.0% to 94.0%
  and questions about facts the store was never told from 3 of 6 to 5 of 6, with no
  dimension falling; neither is a default this package can pick, because what the graph leg
  is worth depends on how much graph a store holds and whether anchoring is right depends
  on whether the questions name entities. `docs/DEPLOY.md` has the trade in full.

- **`bench/anchoring.py` measures anchoring against negatives this repository did not
  write.** The case for `anchored` rested on six negative questions in the Agent Memory
  Benchmark, all six of them ours. This script draws 332 from public data instead, by
  ingesting half of 2WikiMultihopQA and keeping the held-out questions that name no entity
  the store holds. The shipped configuration returns rows for every one of them; anchoring
  returns rows for none. It decides "names" by the same `entity_key` / `key_words` /
  `query_tokens` path `anchor_of` uses, because a substring test disagrees with that rule in
  both directions and moves the number the script exists to report: measured on the shipped
  split, substring matching called 698 questions negatives that the real rule says name a
  stored entity, and threw away 12 that it says do not.

- **`--system memvara-anchored` publishes that configuration in the Agent Memory
  Benchmark.** Same library, same adapter, the two switches on. It is a system of its own
  rather than a change to `--system memvara`, which still means the library's shipped
  defaults, so a result somebody has already quoted keeps meaning what it meant.

- **`MEMVARA_LLM_MAX_TOKENS` bounds how long one runaway extraction can run.** It sets the
  largest response `MEMVARA_LLM=openai` may generate; unset it stays at `OpenAILLM`'s own
  default of 8,192, so no existing deployment changes. `OpenAILLM(max_tokens=...)` has
  always existed — what was missing is that nothing could set it from a deployment, so the
  only lever that bounds a runaway was reachable from Python and not from a compose file.

  It bounds a runaway; it does not shorten an answer. A model stopped by this limit stops
  mid-sentence, and memvara now raises on that rather than storing the unreadable
  remainder, so the turn is reported unextracted and deferred. What a smaller number buys
  is that the runaway ends in minutes instead of half an hour and the worker moves on.
  `MEMVARA_LLM_MAX_CLAIMS` is what actually shortens an answer, and on a server that
  constrains decoding it is still the setting that matters — measured on a 4-core box, an
  uncapped array reached 7,197 tokens and 1,957 s and found 7 of 15 key facts, against 814
  tokens and 165 s under a 12-claim cap, which found 10.

  **Set it from a measured response length rather than an estimate.** A budget under what
  the model actually writes truncates those turns deterministically, so every retry
  truncates too and the turn never lands. `bench/extract_cost.py` prints the largest
  response each arm generated in its `max out` column. A positive integer; `0` and anything
  non-numeric are refused at startup, and `MEMVARA_MODE=cloud` refuses the variable
  outright as it already does for the other five `MEMVARA_LLM_*` settings.
- **`Memvara.merge_predicate(surface, canonical)` and `backfill_predicates()` move the
  claims already filed under a merged-away predicate.** `PredicateRegistry.learn_alias`
  applies from the moment it is learned: the next write of `known_bug` lands in the
  `known_defect` slot, and every claim already stored under `known_bug` stays where it was,
  invisible to the contradiction check and to `history()` of the slot it belongs in. On
  one production store, 599 distinct predicates covered 1,276 claims, and two sessions
  storing the same fact under two names was the usual reason a newer value never
  superseded an older one. `merge_predicate` teaches the alias, persists it, and runs
  `backfill_predicates`, the predicate twin of `backfill_entities`: every claim under the
  old name is re-filed, retired ones included, and each slot that received one is replayed
  in recording order so duplicates fold and older values on a single-valued predicate
  close at the instant the newer one was recorded. Dry-run by default and it teaches
  nothing on a dry run; it returns a `MergeReport` saying what would move. Ids survive,
  nothing is deleted, and each moved claim carries a dated `predicate_rekey` note that
  `why()` shows. Available on `ScopedMemvara` and `AsyncMemvara` too.

- **`Memvara(advise_replacements=True)` and `MEMVARA_ADVISE_REPLACEMENTS=1` add
  replacement advice to `remember()`.** The deterministic contradiction check only ever
  competes claims that share a slot, so a fact stored under a second subject or predicate
  spelling sits beside its predecessor for good. With this on, a `remember()` that added
  a claim and closed nothing asks the model about up to three of the nearest live claims
  in other slots, and names the ones it judged this write to be a newer version of in
  `WriteReceipt.may_replace`. Advice, not action: nothing is closed. The MCP receipt
  renders it as a `may replace:` line that says which closure to pick, and the
  `memory_remember` description tells the model what the line means. Off by default,
  because it is up to three model calls per write, each counted in `llm_calls`. Measured
  on one production store before shipping: a 27B model wrongly named a fresh fact as a
  replacement 9% of the time and a 4B model 35 to 50%, which is why it suggests rather
  than closes, and why the prompt asks three questions before the verdict.

- **`ReplacementJudge`, a new protocol in `memvara.llm`, with `judge_replacement` on
  `OpenAILLM` and `AnthropicLLM`.** Its own protocol rather than a new `LLM` method, so a
  third-party backend written against `LLM` keeps working and simply gives no advice.

- **`OpenAILLM(extra_body=...)` and `MEMVARA_LLM_EXTRA_BODY` send provider-specific
  request fields.** A self-hosted Qwen3 server needs
  `{"chat_template_kwargs": {"enable_thinking": false}}` or it spends the whole token
  budget thinking and returns an empty message. The variable takes a JSON object and is
  refused at startup when it is not one.

- **`recall(valid_at=)` and `memory_recall(valid_at=)`.** The prompt-shaped read can be
  asked about a day: the block is what we believe today was true then, the default
  header names the day, and `include_history=True` lists only values that had ended by
  then. Retrieval is `search(valid_at=)`'s: the candidates are the claims that were
  true on that day. Only the world clock: `as_of` stays off `recall()`, because it
  rewinds belief and would render a record retired since that day into a prompt.
  `memory_recall` refuses `as_of` with a message that says why and points at `valid_at`
  and `memory_search`, and a dated read that matches nothing says which day it looked
  at. Against a hosted deployment `RemoteMemvara.recall(valid_at=...)` raises, as
  `budget` does, because `POST /v1/recall` has no time axis yet. `MemoryAPI.recall`
  declares the parameter; `docs/UPGRADING.md` says what that means for an
  implementation of your own.
- **The demo's structured arm reads with `recall(valid_at=)`.** It used to re-render
  `search()` results itself because `recall()` had no time keyword. `demo.baselines.
  render_recall` is gone with the reason for it, and a historical question's prompt now
  carries the dated header.
- **`bench/longmemeval.py` gained `--rerank`, `--reranker` and `--rerank-model`.** They
  existed only on `bench/locomo.py`, so the cross-encoder had never been measured on
  LongMemEval at all. `build_reranker` and the flag definitions now live in
  `bench/evalkit.py` where both runners share them; `bench/locomo.py` behaves exactly as
  before. Both runners print which reranker ran and over how deep a window, unconditionally,
  because a reranked row that does not state its configuration is not comparable to the row
  above it. Measured on the LongMemEval-S store: the cross-encoder takes overall evidence
  R@12 from 35.1 to 40.1 and temporal-reasoning from 23.1 to 30.2.
  `docs/BENCHMARKS.md` carries the baseline table, which is the first measurement of the
  `--share-store` episode-retrieval configuration.

- **`OpenAILLM(terse=True)` and `MEMVARA_LLM_TERSE_CLAIMS` ask for a shorter claim shape,
  for a self-hosted model that is slow to generate.** The shipped schema requires every
  field on every claim, so a model writes `"when":null,"amount":null,"unit":null` and a
  confidence number for each one. Most of a claim is field names: one claim serializes to
  52 tokens, of which 44 are keys, punctuation and the three forced nulls. Under this
  option `polarity`, `when`, `amount` and `unit` move out of the schema's `required` list,
  so the model may leave them out and `_shape.shape_claims` supplies the defaults it
  already documents. Eight claims — the mean extraction on a 4-core production
  box — are 413 tokens under the shipped schema and 277 under this one, so serialization
  predicts a 33% saving.

  Four fields move out of `required`: `polarity`, `when`, `amount` and `unit`. Each is
  safe because `_shape.shape_claims` already reads it with `.get()` and documents what an
  absent value means, and because none of them carries a decision — an absent field and an
  explicit null reach the validator as the same answer. `memory_type` and `confidence`
  stay required even though the validator can default them, because there the default is a
  decision. Defaulting `memory_type` files every episodic claim as a standing fact, so it
  decays at the wrong rate and a procedural claim never reaches the standing set.
  Defaulting `confidence` puts every claim at 0.5, and `write/reconcile.py` retires an
  incumbent when `claim.confidence >= AUTHORITY_SHARE * incumbent.confidence` with
  `AUTHORITY_SHARE` 0.5 — so a claim that `write/pollution.py`'s R4 discounted to 0.4
  would clear 0.25 and retire the true value it was discounted to protect, where against a
  normal incumbent at 0.95 it does not. That would disable the pollution guard's one
  defence of a ONE-cardinality slot.

  **On what is measured.** A wider version of this schema, which also made `memory_type`
  and `confidence` optional, was measured on the production box at **27% of generated
  tokens with the same 10 of 15 key facts found**: three episodes, the deployment's own
  prompt and predicate vocabulary, a 12-claim cap on both arms, phi-4-mini Q8_0, 2,401
  output tokens against 1,756, prefill unmoved at 2,894. That run is why the numbers here
  are given as a ceiling rather than a promise — the measured saving fell well short of
  what serialization predicted, because the model still spends tokens on values and on
  deciding what to write. **The narrower schema that ships here is now measured too: it
  cuts 12% and finds the same 10 of 15 key facts** — 2,401 output tokens against 2,103 over
  the same episodes, with wall time moving from 155.9 s to 149.9 s at the median, since
  prefill is unchanged and dominates a call this short. The 15 points between the two
  versions were the confidence number and the memory type, and both stayed required for
  the reasons above. How much of the permission a model takes up is a property of its
  habits: the wider schema cut 55% on LFM2.5-1.2B-Instruct against phi-4-mini's 27%. Run
  `bench/extract_cost.py` against your own model.

  It does not bound a runaway. Measured on the same box, an uncapped claims array reached
  7,197 generated tokens on a 900-character turn, ran 1,957 seconds and found 7 of 15 facts
  against the capped arm's 10. `MEMVARA_LLM_MAX_CLAIMS` is what stops that, and this option
  inherits it.

  Off by default, and it is a 400 against hosted OpenAI: strict mode requires every
  declared property to appear in `required`. It is a separate switch from
  `MEMVARA_LLM_MAX_CLAIMS` rather than a second meaning for it, because the two are
  different trades — the cap stops a runaway and costs nothing, while this changes what the
  model is asked to write. Because `memory_type` and `confidence` stay required, a store
  written with this option on holds the same claim shape as one written with it off, and
  ranking does not move. Refused under `MEMVARA_MODE=cloud`, like every other extraction
  setting.

### Documentation

- **The pull request body never names the model that reviewed it.** `CLAUDE.md` and
  `plugin-claude.md` used to say "say which model reviewed" when the session could not
  switch models. The body now says only that the review ran, at what effort, and what it
  found, because no AI or model name may reach GitHub, whether the session or a subagent
  writes the body. `plugin-claude.md` carries the same wording to the seven plugin
  repositories.

- **`CLAUDE.md` and `plugin-claude.md` carry the Karpathy guidelines in full, not a
  shortened copy.** Both files had trimmed the four rules from the upstream source,
  multica-ai/andrej-karpathy-skills, when they were merged in: section 1 was missing its
  "Before implementing:" lead-in, section 2 was missing "Ask yourself:", section 3 was not
  split into a when-editing-existing-code list and a when-your-changes-create-orphans
  list, and section 4 was missing the plan template and the sentence about strong success
  criteria letting you loop independently while weak criteria require constant
  clarification. Restoring the wording changes nothing about which rules apply here; it
  only makes the text match what a session reading the upstream skill would see.
  `plugin-claude.md` carries the same restoration, so it reaches the seven plugin
  repositories that compose their `CLAUDE.md` from it.

- **The Claude context is split so that a session loads the rules it needs and not the
  whole history behind them.** `CLAUDE.md` went from 379 lines to 233 and now carries each
  working rule in one to four sentences under the heading it already used, the Karpathy
  guidelines unchanged, and an index table. The full text of every rule, with the incident
  that produced it, moved to `docs/claude/working-here.md`, and nine pages under
  `docs/claude/` describe one subsystem each with the exact files, classes and functions
  they name. Three files under `.claude/rules/` carry a `paths:` list in their front matter
  and are loaded only when a matching file is read: the tool descriptions rule on
  `memvara/server/tools.py`, the vendored-skill rule on `memvara/skills/` and `plugin/`,
  and the doctest rule on the package's Python files. Nothing was dropped; every rule,
  number and trap in the old file is in one of the three places.

  `plugin-claude.md` was shortened in place from 324 lines to 249, because it is copied
  whole into the seven repositories in `plugin-repos.txt` and so cannot point at a file
  that does not travel with it. Its first line, its single `@@LOCAL@@` splice point and the
  Karpathy guidelines are unchanged. `.gitignore` now ignores the contents of `.claude/`
  rather than the directory itself, so that `.claude/rules/` can be committed while a
  workstation's own settings stay ignored.

## [0.11.3] — 2026-09-06

### Fixed

- **A value of a few kilobytes no longer fails the write on a store with a btree index on
  the entity id.** `entity_key` folded the whole text into the key, so a pasted paragraph
  used as an object became a 3 KB entity id and a 3 KB `object_key`, and Postgres refused
  the row (`index row size 3104 exceeds btree version 4 maximum 2704 for index
  "entities_pkey"`, seen on the hosted service on 2026-09-06). The key is now bounded at
  `ENTITY_KEY_MAX` (512 characters): a longer key is cut to the words that fit and
  finished with a 16-character digest of the whole key, so two long values that share an
  opening stay distinct and the bounded key folds to itself. Keys that fit under the bound
  are unchanged, so no existing entity id or `fact_key` moves. A value whose key was
  already longer than 512 characters in an existing store gets a new identity on its next
  write and is stored as a new value rather than reinforcing the old row;
  `docs/UPGRADING.md` says how to find such rows. The split marker `split_entity` writes
  is folded before it is stored, so a split of an entity at the bound stays under it, and
  `anchored=True` matches a long value by its words without the digest, so a question
  that repeats the value still anchors the claim.

## [0.11.2] — 2026-09-06

### Added

- **`OpenAILLM(extract_system=...)` and `MEMVARA_LLM_EXTRACT_SYSTEM` replace the
  extraction instructions, for a self-hosted small model.** The instructions memvara ships
  close by saying an empty list is a correct answer and the common case. That is true, and
  a model that can weigh salience across a long turn needs to hear it. A small model reads
  it as permission: measured 2026-09-03, phi-4-mini-instruct through llama.cpp returned an
  empty list for every input past roughly 1,300 tokens, and removing that one sentence
  recovered extraction on the same prompt and episodes. Unset keeps the shipped prompt, so
  nothing changes for a hosted model. The environment variable takes a **path**, and a file
  that cannot be read or that is empty is refused at startup rather than falling back —
  a deployment that named it meant to change what the model is told. It replaces the
  extraction instructions only; predicate resolution keeps its own prompt. Under
  `MEMVARA_MODE=cloud` it is refused, like `MEMVARA_LLM_MODEL` and
  `MEMVARA_LLM_MAX_CLAIMS`.
- **`Memvara(write_extraction_deferred=True)` reports a batch that reached tier 2 with no
  model on `WriteReceipt.deferred` instead of `unextracted`.** The default is unchanged:
  with no model configured the content is lost and `unextracted` says so. On a deployment
  where a separate worker reads stored turns later through `reextract()` the same batch is
  queued, not lost, and a receipt saying "lost" sends the caller looking for a fault that
  is not there. The option changes what the receipt says, not what is stored — the
  episodes are committed either way and `pending_extraction()` lists them.
- **`WritePipeline(reject_polluted=True)`, a guard against predicate pollution on
  model-proposed claims — a real value filed under a slot it does not belong to.**
  `reject_ungrounded` refuses invention and says of itself that a claim reusing real
  vocabulary with a misattributed meaning passes clean; this is that case. Measured
  2026-09-03 on `phi-4-mini-instruct` given the 64-predicate vocabulary: one value it had
  found wearing several wrong predicates, `gate / lives_in / "Port 61434"` beside `endpoint`
  and `build_status` for the same value. `Port 61434` is in the turn, so grounding passes,
  and `lives_in` is ONE-cardinality, so storing it would *end* the true fact there. Two
  rules refuse — one (subject, object) under several predicates in one turn keeps every
  known predicate and drops the unknown ones beside them; a place predicate with a digit
  or URL in the object — and a third stores a claim under a novel predicate,
  or a ONE-slot builtin with a digit or URL in it, at `min(confidence, 0.4)`, under the
  reconciler's half rule so it cannot retire an incumbent. Scored against the spike's 255
  claims (`tests/fixtures/phi4_spike/`, now a test): wrong-predicate 46 → 20, duplicates
  32 → 0, keyed facts found 60/90 before and after in every configuration. Counted on the
  new `WriteReceipt.polluted`, with `ungrounded`'s reading rules. Runs before predicate
  acquisition, so a refused duplicate's spelling never costs a model call. On by default;
  `Memvara(write_reject_polluted=False)` turns it off. `remember()` and the fast path never
  pass through it.

## [0.11.1] — 2026-09-05

### Added

- **`Memvara(read_route_roles=False)` turns off the routing a ranked read does before
  the selector sees the turns.** The default stays `True`, the shipped 0.11.0 behaviour:
  the selector sees the user's turns unless the question asks what the assistant said
  (`memvara.retrieve.intent.routed_role`). That rule assumes the `assistant` role holds a
  model's turns, and a store whose two roles are two people breaks it — routing deletes
  one person's turns before the selector sees them. Measured on a 250-question LoCoMo
  sample in the MemoryBench harness, where the harness stores the second speaker as
  `assistant`, 109 questions lost every evidence turn this way (43 of them answered
  correctly, against 76 of the other 141). With the option off the selector's window is
  the reranked list as it stands. Nothing else about a ranked read changes, and a plain
  read never consulted the rule.

### Changed

- **`docs/RELEASING.md`'s job table now describes what `release.yml` runs.** The
  checklist's step 3 listed `check-npm`, `build-npm` and `publish-npm` as jobs a `v*` tag
  starts. `release.yml` has not had them since npm moved to `release-npm.yml`; its five
  jobs are `version`, `ci`, `build`, `publish-pypi` and `publish-testpypi`. The npm train
  is its own section with its own table, every other sentence that named the old jobs
  names the ones that exist, `release/README.md` says the same, and
  `tests/test_npm_release.py` now pins both tables to the workflows' `jobs:` keys so the
  tables cannot drift a third time.
- **The judged LongMemEval accuracy behind 0.11.0's `ranked=True` figure now has a full
  writeup, beside the retrieval numbers rather than instead of them.** `docs/BENCHMARKS.md`
  gets its own section — method, the per-type breakdown, a `gpt-5.4`-selector run
  (182/199, 91.5%) beside the shipped `gpt-5.4-mini` one, an offline screen over all 500
  questions showing the selector is not fitted to the 199 it was scored on (93.7%/6.0% vs.
  93.5%/6.8% gold/non-gold keep), and the per-call cost on the customer's own key (on average
  about 0.35 cents on `gpt-5.4-mini`, about 1.1 cents on `gpt-5.4`). `docs/FAQ.md`,
  `docs/LIMITATIONS.md`, `docs/ROADMAP.md` and the README's benchmark table are corrected
  to point at it instead of stating that no judged number exists. The retrieval figures
  already published are unchanged. No same-harness comparison against Supermemory's hosted
  service exists yet, and the docs say why: their ingest of the sample priced at about $160,
  their open-source engine could not take the bulk ingest, and their published 95% is
  Recall@15, a retrieval metric, not comparable to judged accuracy.

## [0.11.0] — 2026-09-05

### Added

- **`ranked=True` on `search()` and `recall()`: an opt-in read mode that consults a
  model to name which of the reranked turns actually bear on the question**, on the
  caller's own key. `Memvara(read_selector=ModelSelector(llm=...), read_rerank_top_n=...)`
  configures it; every other read is unaffected, and a read that never sets `ranked=True`
  never sees a `read_selector` mentioned, let alone called. See `memvara.select` for the
  protocol, `HybridRetriever.search`'s docstring for the read order, and
  `docs/superpowers/specs/2026-09-04-model-ranked-recall-design.md` for the full design.

  The selector sees one role's turns: the user's, unless the question asks what the
  assistant said (`memvara.retrieve.intent.routed_role`, fourteen phrases, model-free).
  With both roles in its window the long assistant turns took the slots the answer-bearing
  user turns needed — gold-turn recall 0.808 against 0.912 on the parity screen.

  A ranked read is one query-time chat call, billed to whichever key `read_selector`
  was built with — memvara's own cost is unchanged, $0, because the call never reaches
  memvara's infrastructure. `search()` returns a `SearchResults` (a `list` subclass
  carrying `.selection`, the outcome — `applied`, `fallback`, `unconfigured`, `disabled`
  or `key_rejected`); `recall()`'s text block ends with a `RECALL_UNRANKED` line whenever
  the model did not actually rank it, so a caller reading the block sees the order it
  received rather than assuming the order it asked for.

  **The default read path is unchanged**: no `read_selector` configured is the shipped
  default, `ranked` defaults to `False`, and a plain read imports nothing this adds.

  Measured on LongMemEval-S, a 199-question stratified sample, one judged run, gpt-5.4
  reader and judge, through the hosted service's read path with gpt-5.4-mini as the
  selector: 177 of 199 correct (88.9%) at a median context of 549 tokens, against 135 of
  199 (67.8%) for the same retrieval rendered without the selector at the same budget, and
  172 of 199 for a 4,089-token control without it. Reader self-disagreement on identical
  prompts is 7.8%, so single-run differences under about 8 questions are noise.

- **`bounded_claim_schema(max_claims)`, `OpenAILLM(max_claims=...)` and
  `MEMVARA_LLM_MAX_CLAIMS` to reach it from a server**, for a backend that constrains
  decoding. Unbounded, "one more claim" is permanently a legal
  continuation, which is only safe for a model that stops on its own: a backend that
  compiles the schema to a grammar — llama.cpp, vLLM — has no legal way to end a response
  the grammar still permits to continue, so a model that begins restating itself runs to
  its token limit still emitting well-formed claim objects and the reply arrives as
  truncated JSON. Everything in that response is lost, including the real claims that came
  before the restatements. Measured against phi-4-mini through llama.cpp, one extraction in
  three was lost this way.

  **The cap is opt-in, not part of `CLAIM_SCHEMA`, because OpenAI's strict mode rejects
  `maxItems`** — capping the shared schema would 400 every hosted extraction in order to
  protect a self-hosted one. The default is 32: above every well-formed response measured
  (19 or fewer) and below the observed runaway (past 35).

  `MEMVARA_LLM_MAX_CLAIMS` takes a positive integer and refuses anything else at startup
  rather than clamping it: `0` would forbid every claim and make extraction a silent
  no-op, and a typo falling back to uncapped would leave a grammar backend with the exact
  failure the cap was set to prevent. Like `MEMVARA_LLM_MODEL` it is refused under
  `MEMVARA_MODE=cloud`, where extraction runs inside the deployment and a value named here
  would be read and never used.

  Nothing changes for the hosted backends: the default is uncapped, and their request
  bodies are byte-identical to before.

### Changed

- **`test_every_schema_satisfies_strict_mode` now denies the keywords strict mode
  rejects**, not just the object-shape rules it required before. Its promise was to keep a
  schema edit from breaking the OpenAI path, and it could not see the largest class of
  such edits: `FakeCompletions` returns a canned payload without validating the schema, so
  an unsupported keyword left the whole suite green and failed every real call.

### Fixed

- **A ranked read with `k <= 0` returned a bare `SearchResults()`, its `.selection` stuck
  at `None` and indistinguishable from a plain read's.** The early return now only fires
  for a plain read; a ranked call falls through to the ordinary path and reports a real
  outcome — `unconfigured`, `disabled`, `key_rejected`, `applied` or `fallback` — the way
  every other ranked call does.

- **An unconfigured ranked read still paid for the work "unconfigured" promises to
  skip.** With `rerank_ranked_only` set, it widened the candidate-gather depth and ran the
  shared cross-encoder reranker anyway. Both the reranker gate and the depth calculation
  now key off whether a selector actually ran on this call, not off the raw `ranked` flag.

- **A configured selector with no reranker was starved to a `k`-sized candidate pool
  instead of `rerank_top_n`,** because the depth calculation widened only when a reranker
  was active. It now also widens for a real ranked call, reranker or not, since the
  selector needs the same candidate pool either way.

- **An empty candidate list still counted as `retrieval.model_query` and
  `retrieval.select_ms`,** even though `ModelSelector.select()` never dispatches a call
  when there is nothing to ask about. Both counters are now skipped on an empty candidate
  list, matching the call `select()` actually made.

- **A provider SDK's own timeout exception, when it is not Python's builtin
  `TimeoutError`, was counted as `reason=error` instead of `reason=timeout`.**
  `ModelSelector` now recognizes a deadline overrun surfaced through the SDK's exception
  as well as through its own, so a timed-out call is billed and reported as a timeout
  either way.

- **The `memvara.select` module doctest was plain prose**, never collected by
  `--doctest-modules`, and referenced a name the module never defined. It is now a
  runnable example against a fake selector, so an edit that breaks the documented usage
  fails the suite instead of passing silently.

## [0.10.0] — 2026-09-03

### Added

- **`episode_score_floor`, which makes `max_episodes` a ceiling rather than a target.**
  Keep an episode while it scores at least this fraction of the best one, and stop where
  the curve falls off. **It ships at `0.0`**, which takes `max_episodes` regardless and is
  today's behaviour exactly.

  One budget is spent on every question, and questions differ in how much evidence they
  need by a factor of three. Measured on LongMemEval-S, a multi-session answer needs a
  median of 24 turns of gold evidence and a single-session-assistant answer needs 8 — and
  both are served 15. The first is cut mid-evidence and scores 75.5%; the second is
  over-served and scores 100%.

  The score curve says which case a query is in without anyone knowing its type. The
  fifteenth turn's score as a fraction of the first's is 0.60, 0.58 and 0.55 for the three
  categories below parity — still on a plateau of comparable evidence — and 0.47, 0.39 and
  0.35 for the three at parity, well past the cliff. That ordering matches the accuracy
  ordering across all six categories.

  Measured at `0.55` over 199 stratified questions against a fixed cap of 15: **median
  context tokens down 10% at no measurable cost in accuracy**, which went 86.4% to 87.4%.
  Read the token figure as the result and the accuracy figure as a reassurance: paired
  over the same questions the floor wins 8 and the fixed cap 6, an exact p of 0.79, so
  the accuracy difference is one or two questions and would plausibly reverse on another
  sample. The token reduction is a direct measurement rather than a judged outcome.

  Multi-session and temporal reasoning rose, the categories already at parity were
  unchanged, and depth ranged from 1 to 30 turns with nothing reaching the ceiling — so
  the floor decided every query.

  **Relative, not absolute**, and the distinction matters: `min_score` already refuses
  evidence that is weak in itself, while this asks whether a result is weak *beside the
  rest of this answer*, so a query whose whole result set scores low keeps its plateau.
  The best match survives any floor, including `1.0`, because an empty answer is worse
  than a thin one.

  `0.55` was chosen from the corpus it was then evaluated on. It sits between the two
  clusters above, which is a defensible boundary, but a second corpus is what would show
  whether the value generalises.

- **Event time and quantities on the write path.** Both write tiers now resolve the
  temporal expression a turn carries and store it as `valid_from`, with the precision it
  was resolved at; and a claim can carry one measured quantity.

  The defect this fixes: `valid_from` was hardcoded to the episode's timestamp on both
  paths and the extractor was never asked when the described event happened, so the world
  clock and the belief clock recorded the same thing for every extracted claim. "I ran 30
  minutes yesterday", said on the 20th, was stored as an event on the 20th.

  - **`memvara/write/when.py`** resolves an expression against an anchor, deterministically
    and with no model. The extraction model reports the expression it saw and never
    computes a date. Weeks are ISO weeks; seasons are meteorological with winter spanning
    the year boundary; month and year subtraction clamps to the last valid day, so one
    month before 2026-03-31 is 2026-02-28. It returns `None` rather than guessing, and the
    caller then falls back to the episode timestamp exactly as before.
  - **`Claim.temporal_precision`** records how coarse `valid_from` is, or `None` when it
    came from the fallback. Resolving "last month" to the 1st invents a day nobody said,
    and without this a reader can only take the stored instant as an exact onset.
  - **`Claim.amount` and `Claim.unit`**, generic to any predicate and outside claim
    identity, so 70kg and 71kg remain one slot that updates rather than two facts that
    never supersede. At most one quantity per claim. `normalize_unit` folds spellings and
    converts nothing.
  - **`packs/events.toml`**, loaded with `MEMVARA_PREDICATES=events`: twelve event
    predicates, every one multi-valued, because `Cardinality.ONE` would make "visited
    Paris" silently retire "visited London".
  - **`SCHEMA_VERSION` 8 to 9** adds the three nullable columns. No `Store` protocol
    method changed.

  **Supersession now runs on temporal bounds rather than a scalar.** Two boundaries order
  confidently only when their intervals do not overlap; overlapping ones fall back to
  `recorded_at`. With no precision on either side this is exactly the comparison it
  replaces, including that an equal `valid_from` leaves the stored claim supersedable.

  **A claim with no precision can never be confidently after one that has a precision.** A
  fallback timestamp bounds a fact's onset from above without locating it, so it cannot
  establish that its fact began later than a stated boundary. Without this, "I live in
  Berlin" followed by "Actually, I moved to Lisbon last month" left the store believing
  Berlin.

  **Nothing is backfilled.** A claim written before this has `valid_from` meaning the
  conversation's timestamp and `temporal_precision` `None`, which is the truthful record of
  what was known; inventing event times for existing rows would be the forged history this
  library exists to prevent.

- **`anchored` reaches the hosted facade and the three read tools.** `RemoteMemvara`,
  `ScopedRemoteMemvara` and their async twins take `anchored` on `search()`, `recall()`
  and `ask()` and send it only when set, so a server from before the field refuses the
  request rather than answering unfiltered as though it had honoured it; and
  `Explanation.anchor` is read off the wire when the server sends it, with `None` for a
  server that does not. `memory_search`, `memory_recall` and `memory_ask` take `anchored`
  too, each with a description that says when to set it and when not to — a question
  about a specific person, service or ticket, and not a topic-style question that names
  nothing, because the filter drops a memory the query names only by a paraphrase of its
  subject. The server side is a companion change in `memvara-cloud`; until it is
  deployed a hosted caller setting the flag gets a 422 rather than an unfiltered answer.

  `MemoryAPI.search`, `.recall` and `.ask` declare the parameter and the three handlers
  always pass it, so an alternative implementation of that protocol has to accept
  `anchored` or every call from those tools raises `TypeError`. `docs/UPGRADING.md` says
  how to find one.

- **`search(anchored=True)`, and `Explanation.anchor` on every result — a way to say
  "nothing here is about that" that needs no number.** Retrieval always returns
  something: asked *where does Oscar live* of a store that has never heard of Oscar, it
  ranks somebody else's city first at a score that looks like every other answer.
  `min_score` was the only lever and it needs a floor nobody has on day one — and the
  Agent Memory Benchmark holds a case no floor reaches: *which region is Project Chronos
  deployed to* scores 0.450 against a store holding Project Atlas, above two genuine
  answers at 0.410 and 0.417.

  Every result now says what tied it to the question. `Explanation.anchor` is
  `"subject"` or `"object"` when the question names that end of the claim, `"path"` when
  the graph leg reached it by walking out of a claim that was named, and `None` when
  nothing did — the row surfaced on vocabulary alone. `anchored=True` on `search()`,
  `recall()` and `ask()` drops that last kind before the cut, on `Memvara`,
  `ScopedMemvara` and both async facades. The match is on the folded entity keys the
  write path already stamped, so no entity extractor runs over the query; the self
  subject is named by a pronoun, a possessive is a mention, and a learned alias widens
  the match under the reader's own owner (`EntityRegistry.spellings`).

  Measured on the Agent Memory Benchmark through the adapter with the flag set (the
  shipped adapter is unchanged, so the published table is too): `irrelevance` 3/6 → 5/6
  at both the shipped configuration and `read_w_graph=1.0`, overall 92.0% → 93.0% and
  94.0%. At the shipped defaults it costs one `multi_hop` question that plain search got
  right by vocabulary alone — `Globex/hq_city=Munich` for *in which city is Bob's employer
  headquartered*, with `Initech/hq_city=Austin` a hair behind it — and with the graph
  leg on the walk from Bob's own row earns it back as a `"path"`. The third negative is
  about the reporting service's authentication strategy; the store does hold a row about
  the reporting service, so anchoring correctly keeps it, and telling that row from the
  answer is a question about the *predicate*, which this does not judge. It is a filter
  on claims: an episode has no subject to name and the episode leg is unaffected.

  Not yet on the hosted facade. `RemoteMemvara.search` does not take the keyword, so a
  caller against memvara-cloud gets a `TypeError` rather than a silently unfiltered
  answer, until the server side lands — and a hosted result's `Explanation.anchor` is
  `None` because the wire does not carry it yet, not because nothing named the row.

- **`MEMVARA_LLM=openai` selects the OpenAI-compatible backend, which was finished and
  unreachable.** `OpenAILLM` has shipped complete since the `memvara[openai]` extra
  landed — Chat Completions with `strict: true` and explicit refusal handling — but
  `_BACKENDS` never named it, so the one value that would have selected it was a startup
  error. Wiring it up costs one tuple entry and one helper.

  The endpoint needs no variable of memvara's own: the adapter constructs its client
  through the official SDK, which reads `OPENAI_BASE_URL` and `OPENAI_API_KEY` from the
  environment itself. So a local vLLM, llama.cpp server or Ollama shim is reachable by
  pointing `OPENAI_BASE_URL` at it. What that does need is a model name, since
  `OpenAILLM`'s default names nothing on a self-hosted server — `MEMVARA_LLM_MODEL`, the
  one variable added, refused under `MEMVARA_MODE=cloud` alongside `MEMVARA_LLM` and
  `MEMVARA_EMBEDDER` for the reason all three share.

  `OPENAI_API_KEY` must be set even against a server that ignores it, because the SDK
  refuses to construct a client without one. That refusal is now a startup `ConfigError`
  naming the variable rather than a traceback out of `build_memvara` on the first turn
  that reached extraction.


- **GitHub Copilot CLI is a supported hook host.** `plugin/hooks/hosts/copilot.py`, with
  every value measured against Copilot CLI 1.0.82. It registers Claude Code's four event
  names on purpose: Copilot fires either casing and the casing decides the payload, so
  PascalCase delivers `session_id`/`tool_name`/`transcript_path` and the field map is
  Codex's rather than a fifth vocabulary. The reply envelope is flat — the nested
  `hookSpecificOutput` form delivers nothing there — and capture is declared synchronous
  because an async hook holds the turn open rather than being deferred.

  `lib/transcript.py` grew a third reader for it. Copilot keeps the typed prompt and the
  model-facing copy in separate fields; mining the typed one makes this host immune by
  construction to reading our own injected recall back in as conversation.

- **`bench/hosted.py` — measure retrieval against your own store.** Every
  published benchmark runs on a corpus built for it; this runs on the store
  you have. Four numbers from an owner-authored probe file: hit@k and mean
  gold-rank, false-injection rate on questions the store cannot answer, and
  self-retrieval@1, which pins the recorded defect where a claim's own text
  returns a different, higher-confidence claim. Probes stay private to the
  store; `--draft` and `--seed-from-recalled` help author them and refuse to
  emit anything a person has not reviewed. `--seed-from-recalled` samples the
  recall hook's per-session state files, which hold one query each — that
  session's most recent prompt, truncated to 300 characters and expiring after
  fourteen days — so it seeds from session tails, not from a log of every
  recall.

  Both read surfaces are queried at `--min-score`, whose default resolves
  exactly as the recall hook's own `_min_score()` does — `MEMVARA_RECALL_MIN_SCORE`
  when set, else `MIN_SCORE` — so a recalibrated store measures its shipped
  floor rather than the constant. Measuring an unfloored read path would
  measure a configuration no shipped surface uses. False-injection therefore counts how
  often the *shipped* floor still injects on a question the store cannot
  answer, a number that can land anywhere; `--min-score 0` reproduces the
  unfloored path, where it is 100% by construction.
- **The benchmark's cost columns say what they do not measure**, and `Usage` has a
  `tokens` field. Both were named in the plan the benchmark was built from and neither
  had shipped: storage operations and model tokens were absent, and an absent metric
  reads as a zero one.

  `tokens` counts prompt and completion together. Every system shipped here reports `0` —
  a measurement, not a blank, since all three report `llm_calls=0` — and the field exists
  for adapters that do use a model, which would otherwise have to hide the cost that
  dominates their bill in `extra`, where nothing compares it.

  **Storage operations are not measured and now say so.** They cannot be, through a
  system-neutral interface: SQL statements and page reads live below every adapter's
  public API, and instrumenting one system's internals would produce a column only that
  system could fill. `db_reads` is a different quantity and the docs distinguish them.
  Memory footprint is disclosed as unmeasured on the same grounds.

  Two guards landed with it, both for the class of defect rather than the case. One
  asserts the published result-schema table names exactly the fields of `Usage`, in both
  directions — a field added without a doc entry and a doc entry surviving a rename are
  the same defect from two sides, and the last two renames (`db_writes` to `rows_stored`,
  `embedding_calls` to `texts_embedded`) were each caught by a reviewer rather than by
  the suite. The other asserts the report has a label for every field: the cost block
  hardcoded one line each, so `tokens` was added to `Usage` and simply not printed.

  `test_a_result_carries_no_secrets` scanned for the substring `token`, which the new
  cost field tripped. It matches on word boundaries now: `\btoken\b` finds
  `"token": "sk-live-…"` and does not find `"tokens": 0`. The first attempt deleted
  `token` outright, which silenced the false positive and quietly dropped
  `refresh_token`, `api_token` and a bare `"token"` with it — a guard tuned by what it
  happens to reject rather than by what it is for. The patterns are a named constant now,
  and fourteen cases pin them: nine credentials that must be caught, five cost fields
  that must not.

  The schema guard had the same shape of defect in its own regex: `[a-z_]+` cannot match
  a field name containing a digit, so a correctly documented `p95_ms` would have failed
  it. The sibling `latency` row already carries `query_p50_ms` and `query_p95_ms`.

- **The Agent Memory Benchmark is reflected in the documents that describe this
  project's evidence, and memvara's adapter now counts what it embeds.** Three gaps found
  by auditing the shipped benchmark against the plan it was built from, rather than by
  anything going red.

  `docs/ROADMAP.md` did not mention the benchmark at all — 0 occurrences — which for the
  document whose organizing theme is credibility was the wrong silence. It now carries it
  as *4d*, beside the other Phase 4 measurements, with the result stated as measured:
  three points over a numpy baseline, the whole lead in `temporal`, `retrieval` lost, and
  `irrelevance` a three-way tie. *What is still missing* gains the two things that are
  honestly missing — nobody outside this repository has reproduced it, and two of its
  seven dimensions do not yet discriminate.

  `CONTRIBUTING.md` told contributors the `bench/` conventions and never mentioned
  `benchmarks/`, so somebody arriving to add an adapter had no route to the guide written
  for them.

  `Usage.embedding_calls` read `-` for memvara — *not measured*, honest, and it left the
  system doing the most embedding as the one with no figure. A counting wrapper around
  `HashingEmbedder` reports **520**, against `vector-rag`'s 279, and the split is exact:
  241 claims plus 262 source episodes on the way in, then one per unprobed question.
  memvara embeds the claim *and* the turn it came from, which is what lets `why()` answer
  later. The wrapper delegates `name` and `dim` so `memvara.embed.fingerprint` derives the
  same identity as the bare embedder and a file-backed store still reopens.

  A review of that work found two more, fixed with it. `Usage.embedding_calls` was the
  one cost field still without a docstring — the same undefined-field condition that had
  just cost a published number one commit earlier — and it immediately grew the same
  split: memvara counting texts, `vector-rag` counting requests, agreeing only because
  neither batches. It is now `texts_embedded`, defined as texts, because batching is an
  implementation detail of an embedding API and counting requests would report identical
  work as orders of magnitude apart. The rename is disclosed in the result-schema section
  rather than left to be discovered; it happened before anything consumed the schema, and
  `benchmark_version` is unchanged because no score moved.

  And the adapter interface is **five** methods, not four. `registry.build` has always
  required `reset`, `remember`, `query`, `usage` and `close`; `adapters/base.py`'s
  docstring named four and omitted `usage`, and four other documents copied the count —
  so a contributor following the prose would learn about `usage` from a `TypeError`.
  Wrong in every copy from the start, which is why nothing could disagree with it. A test
  now scans every document that states a count against the list the registry enforces,
  and fails naming the file and line.

  No score changed: 92.0 / 89.0 / 50.0, and `datasets/v1` is untouched.

- **`tests/test_docs.py` refuses a wording this project has already corrected.** Two
  entries, both earned: the sentence about what `add()` costs, and "every read takes all
  three". Between them they had six live copies across five files, none found by the
  suite and none by the author of either fix — who knew which file they were editing,
  which is exactly why the copy that survives is never that one.

  It scans **every shipped markdown file**, which is wider than the reader's path that
  `tests/test_doc_links.py` walks. That set is `README.md`, `docs/` and `examples/`; the
  copies off it matter as much — the packaged skill under `memvara/skills/memvara/`, its
  mirror under `plugin/skills/`, and the `README.md` files in `npm/`, `plugin/`, `demo/`
  and `release/`. The packaged skill is the sharpest of those: its tool list rotted this
  same way once, and it is vendored by sha into seven downstream repositories, so a wrong
  sentence there is a wrong sentence in all of them. `CHANGELOG.md` is the one exclusion,
  since it quotes each wrong form inside the entry recording the correction, and scanning
  it would go red on the evidence that the fix happened.

  **The patterns are loose on purpose, and spaces in them match line breaks.** These
  files are hard-wrapped, so a wording that sits on one line today lands across two the
  moment a word ahead of it changes. The first version of the second entry also required
  `read` and `takes` to be adjacent, and so matched neither *"Every read in the API
  takes"* nor *"every read below takes"* — two live copies, in the commit that added the
  guard. A pattern that only matches the exact sentence already fixed is a guard that
  reads as protection and is not.

  **What it does not do is worth stating, because the name suggests otherwise.** It
  catches a wording coming *back*. A fresh overstatement in fresh words passes it, and
  nothing in the suite sees that. The list is a record of mistakes made, not a model of
  the API, and the time to add an entry is after correcting a claim that turned out to
  have copies.

- **The Agent Memory Benchmark** — a public, reproducible benchmark for memory systems in
  general, in `benchmarks/agent_memory/`. It measures what happens to a fact that
  changes: current state, historical state, contradiction resolution, provenance,
  knowledge time, retrieval among distractors, cost and latency. 262 events, 100
  questions, 16 scenarios, no API key, no network, about a second per system.

  ```bash
  python -m benchmarks.agent_memory --system memvara --system naive --system vector-rag --compare
  ```

  **It is not a memvara benchmark, and it is deliberately possible to lose it.** The
  dataset, the questions and the scorer never mention a system; everything system-specific
  is behind a four-method adapter interface, and `--system` accepts a dotted import path so
  a memory system in another repository is scored without forking this one. Two baselines
  ship beside the memvara adapter: `naive`, a dictionary of current values, and
  `vector-rag`, retrieval over the whole write log with one clock. Neither is a strawman —
  `vector-rag` is completely correct on current state, provenance, change time and
  knowledge time.

  **Measured, at the commit this landed in:** memvara 92.0% overall, `vector-rag` 89.0%,
  `naive` 50.0%. The three points separating memvara from a numpy baseline are entirely
  the `temporal` dimension (100.0% against 91.5%), and the four questions that separate
  them are the four delayed-knowledge and correction scenarios — where news arrived after
  the fact, so "what was true then" and "what had we heard by then" are different answers
  and one clock has to give the same one to both. **memvara loses the `retrieval`
  dimension** (64.3% against 71.4%) and is the worst of the three on `multi_hop`, at 1 of
  6; `irrelevance` is a three-way tie that discriminates nothing. All of that is in the
  report rather than in a footnote.

  A second review of the branch found three more, all fixed here: `Usage.db_writes` was
  undefined, so memvara reported rows stored while the baselines reported write calls and
  the published table compared them under one heading — it is now `rows_stored`, means
  rows for all three, and reads in the right direction (naive 193, memvara 241,
  vector-rag 262, so the dictionary holds *fewer* rows and memvara's 48 extra are what
  buys the temporal result); `_is_correction` ignored cardinality and told `remember()`
  that 30 multi-valued writes were corrections, which memvara's own MANY handling
  absorbed rather than the adapter getting right; and the leaderboard sliced dimension
  names to 13 characters, printing `knowledge_tim`.

  Line endings are pinned on both sides. `datasets/build_v1.py` wrote its two `.jsonl`
  files with `newline="\n"` and `metadata.json` without it, so on Windows the generator
  emitted CRLF for one file of the three — one call out of three, in a file nobody
  rereads once it works. All three now go through one writer. `RunResult.write` had the
  same latent bug and is fixed with it: nothing compares a result file's bytes today,
  which is exactly why it would have gone unnoticed until two runs from different
  platforms were diffed.

  `.gitattributes` pins `benchmarks/agent_memory/datasets/` to `eol=lf`. The dataset is
  a byte-exact artefact — the suite regenerates it and compares bytes, and CI diffs the
  regenerated copy against the committed one — and nothing declared its line endings, so
  Git for Windows checked it out as CRLF and the comparison failed on the windows-latest
  job and nowhere else. It is the repository's first `.gitattributes`, deliberately
  scoped to these three files rather than declared repository-wide.

  Those figures replace an earlier set (90.0 / 88.0 / 49.0) that this branch briefly
  carried. Investigating memvara's `retrieval` loss found two defects in the harness
  rather than in any memory system: the memvara adapter searched ended and retired claims
  for present-tense questions, so a value nobody held any more outranked the right one;
  and the three adapters fed their retrievers three different strings, which made
  `retrieval` a comparison of adapters rather than of retrievers. Both are fixed, the
  index text now comes from one shared function, and both fixes raised **every** system's
  `retrieval` score. No question, gold answer or scoring rule changed.

  Gold answers are authored by hand in `datasets/build_v1.py` and derived independently in
  `timeline.py` from four published supersession rules; the suite asserts the two agree on
  every question. Two derivations that must match is the only defence against a scoring bug
  that every system fails identically, which nobody questions because the numbers look
  plausible.

  Scoring is deterministic — normalized matching, published aliases, exact set equality,
  ISO-8601 dates, and no LLM judge in any mode — so `--repeat-check` runs a system twice
  and asserts the verdicts are identical. `--show-failures` prints each wrong answer beside
  the fact's real timeline with a named reason, which is more use to a developer than the
  score.

  Two spellings reach it: `python -m benchmarks.agent_memory` is canonical and
  `python -m benchmarks.agent_memory.run` is an alias for people who reach for the
  longer name first. Both call `cli.main`, so there is no second implementation to
  drift, and `run.py` guards on `__name__` because — unlike `__main__.py` — it has an
  importable dotted name and would otherwise run the whole benchmark on import.

  Distinct from `bench/temporal.py`, which stays what it was: this repository's own
  regression suite for the two clocks, memvara-only, probing `get_all()` directly. The new
  benchmark is system-neutral, has a committed versioned dataset, an adapter interface, a
  published result schema and a public report at
  `docs/benchmarks/agent-memory-benchmark.md`.
- **`docs/LIMITATIONS.md`, holding what was *Honest limitations* in the README.** Every
  bullet moved unchanged; only the links were respelled relative, which is the convention
  inside `docs/` and the reason they were absolute in the README (that file is the PyPI
  project description, where a relative link resolves against pypi.org).

  Nothing was dropped or softened by the move. The README keeps two ways to reach it — a
  row in its documentation index, and a sentence under *Measured* saying that what those
  numbers do not cover is on that page, since the caveat most often quoted wrongly is
  that the LOCOMO and LongMemEval figures are retrieval rather than answer accuracy.
  `docs/FAQ.md` and `docs/concepts/why-memvara.md` both pointed at the README section and
  now point at the page.

- **The README shows the 90-second demo**, embedded from
  `releases/latest/download/demo.gif`. The three questions the demo answers — where does
  Alice live now, where did she live in March, where in January — are the point of the
  library, and a reader gets them before deciding whether to install anything.

- **The demo GIF is published as a release asset, at a URL that never changes.**
  `.github/workflows/demo-gif.yml` records the demo and attaches `demo.gif` to a GitHub
  Release when one is published, so `releases/latest/download/demo.gif` always resolves
  to the current demo and the README can embed it once. Nothing is committed: the GIF is
  1.1 MB against a 2.3 MiB packed history, so a commit would make one binary about a
  third of every clone and each regeneration would add another copy permanently. It is
  also now in `.gitignore`, because the command the demo's README gives writes it into
  the working directory.

  **It attaches to a release and never creates one.** Firing on a tag push and creating
  the release would announce a release before the human approval `release.yml`'s `pypi`
  environment exists to require — one that might never reach PyPI — and, with no
  `--prerelease` flag, would move `releases/latest` onto a release candidate. So a person
  publishes the release and this job only decorates it. `workflow_dispatch` with a tag
  attaches the asset to a release that already shipped.

  **On a dispatch the tag says where the asset goes, not what is recorded**: the GIF
  comes from the ref the run was started on. Those are the same thing on a release and
  come apart on a backfill, which is what dispatch is for — `v0.9.0` predates the demo,
  so there is no `record_gif.py` at that tag to run. The consequence to know is that
  backfilling an old release puts a recording of newer source on its release page, and
  at `releases/latest/download/demo.gif`. That is the trade for having one URL the README
  can embed, and it is the same reason the GIF is a build product rather than something
  a release carries a copy of.

  The job reads the file back before uploading it: frame count, how many frames carry
  ink, and whether the delays still add up to about ninety seconds. Those are the three
  ways this pipeline fails while exiting 0 — a font that resolved but drew nothing, a run
  that stopped part-way, and pacing that collapsed.

- **`examples/temporal_memory_demo/record_gif.py`, a third way to record the demo.** The
  two routes the README already gave both want tooling a bare container does not have:
  VHS needs a Go toolchain, `ttyd` and `ffmpeg`, and asciinema needs a terminal to attach
  to. This one needs Pillow and nothing else. It encodes **one frame per output event**
  rather than at a frame rate: the demo is ninety seconds of mostly still text, so 10fps
  would be nine hundred frames that are almost all identical, where fifty-six reproduce
  the pacing exactly at about a megabyte.

  It sizes the canvas to the content rather than to a nominal window, which is where it
  differs from `demo.tape`: 811×534 against the tape's 1000×760, which is four-fifths
  empty for the first half of the run. `--cols 98 --rows 37` makes the two match. Both
  failure modes that would otherwise surface as a blank frame or a screen of tofu — no
  Pillow, no monospace font carrying U+2500 — are refusals that name the fix.

  **It is deterministic, which is the property that makes it worth having.** The demo
  runs for real — a real store, real `memvara` calls — but on a virtual clock: `time.sleep`
  advances a counter instead of waiting, so the frame delays come from the schedule
  `demo.py` already declares (`BEATS`, and the per-line holds) rather than from a
  stopwatch. The same source therefore always produces the same bytes, which is what
  would let a check regenerate the GIF and tell whether it is stale. A measured recording
  cannot answer that: two ninety-second runs of the same script differ by a few
  milliseconds a frame, so they differ in bytes while being equally correct. The replay
  also takes about two seconds rather than ninety.

  `--live` keeps the measured recording for anyone who wants wall-clock evidence rather
  than a replay. That one runs under a pty rather than a pipe, because a program writing
  to a pipe is block-buffered and would collapse ninety seconds of pacing into one burst
  at exit. It is POSIX-only for the same reason — a pty is — and refuses on Windows
  naming the flag to drop; the default replay runs everywhere `requires-python` does. The two were checked against each other and produce
  **pixel-identical frames** — the virtual clock is a statement about time, not about
  what the program printed. `tests/test_examples.py` pins both halves: that two replays
  agree, and that what they replay is the transcript `expected-output.txt` holds. Both
  assert on the event stream rather than on an encoded GIF, so they hold without Pillow,
  which is not a dependency of memvara or of its `dev` extra.

  The section intro said a recording "needs a terminal" and that none had been generated;
  the first half is no longer true and the second never belonged in a file that outlives
  the session that wrote it. It now says what is true: no GIF is checked in because a GIF
  is a build product, and here are three ways to make one.

- **`examples/`, and a test suite that runs it.** Three programs a developer can run
  straight after `pip install memvara`: `temporal_memory.py` (one person moves twice, and
  the same question gets three different correct answers), `coding_agent.py` (an
  engineering decision, its supersession, its date and the turn it came from), and
  `temporal_memory_demo/` (the same story paced for a 90-second screen recording).
  `tests/test_examples.py` runs all three in a subprocess — as a reader would, without the
  repository on `PYTHONPATH` — and asserts on what they print, so an example cannot drift
  from the library the way a snippet in a document can. All three run on every interpreter
  `requires-python` names: `coding_agent.py` declares its vocabulary as `PredicateSpec`s
  rather than loading the shipped `decisions` pack, because a pack is TOML and `tomllib`
  arrives in 3.11 — an example a supported interpreter cannot run is worse than one that
  spells out four extra lines. The demo sets its own stdout encoding to UTF-8 for the same
  class of reason: its rules are box-drawing characters, and on Windows `sys.stdout`
  defaults to cp1252, which has none of them. The demo's transcript is a golden
  file (`expected-output.txt`) rather than strings in the test, so the script, its README
  and the test cannot become three versions of one thing. **No GIF or video is checked
  in**: `demo.tape` records one deterministically with VHS, and a binary regenerated by
  hand goes stale without going red.

- **A documentation tree with a route through it.** `docs/README.md` is the index,
  `docs/FAQ.md` sits beside it, and thirteen new pages sit under `getting-started/`,
  `concepts/`, `guides/`, `integrations/` and `reference/` — including the two
  explanations the repository did not have anywhere:
  [Why Memvara?](docs/concepts/why-memvara.md), which states the five questions a memory
  layer has to answer that retrieval does not, and
  [RAG and memory](docs/concepts/rag-vs-memory.md), which is about how the two compose
  rather than which one wins. The FAQ answers eleven questions against the
  implementation. `docs/reference/architecture.md` draws the real module map in Mermaid.
  Every page a reader can arrive at now ends with a navigation footer, and
  `tests/test_docs.py` fails if a new one does not.

- **`tests/test_docs.py` also executes the getting-started pages.** Nothing ran the
  documentation before this, and one page did not survive being run: `first-memory.md` had
  an `added[0]` after a write that reinforced rather than added, a history printed in the
  wrong order because one write in the slot was undated, and two `forget()` variants shown
  as alternatives but written as a sequence. All three read perfectly and none of them ran.
  Every python block on a page in `RUNNABLE_PAGES` now executes in reading order, in a
  subprocess from a temporary directory; a block that is an illustration rather than a step
  says so in the source with `<!-- runnable: no — <reason> -->`, which renders as nothing.

- **`tests/test_docs.py`,** which checks three things nothing checked before. The README's
  links are absolute — they have to be, because `README.md` is also the PyPI project page,
  where a relative link resolves against `pypi.org` and 404s — so `test_doc_links.py`
  skipped every one of them by design, leaving the most-read file in the repository as the
  only one with unchecked links. These resolve them back to paths in the checkout and
  check the file and the heading. It also pins the fourteen-tool table in
  `docs/integrations/mcp.md` against `memvara/server/tools.py`, the same guard
  `tests/test_init.py` already puts on the packaged skill's copy, and refuses a relative
  `href=` in the README's raw-HTML badge row — which is where the licence badge's broken
  PyPI link was sitting.

- **`keywords` and `classifiers` in `pyproject.toml`, and a `Documentation` URL.** The
  project page carried neither, so PyPI's search matched it on its own name and its
  description line, on an index where the terms people type are "agent memory" and
  "bitemporal". `tests/test_packaging.py`'s hand parser learned multi-line arrays to read
  them, pinned against `tomllib` by the agreement test as before.

### Changed

- **A question names a predicate in whatever form it inflects it, so the graph leg
  now runs on chained questions that name their relations as verbs** (#150). `team_lead`
  is asked as *who leads the team*, `deploy_region` as *where is it deployed*, `owned_by`
  as *the team that owns it*, and the intent gate matched predicate names token for
  token, so four of the Agent Memory Benchmark's six chained questions read as a question
  about one slot and had the walk switched off. Both sides now fold through
  `schema.word_stem`, the same fold the registry already uses to decide that `employer`
  and `employed_by` are one predicate. One predicate is still one slot: *which region is
  Project Atlas deployed to* stays a lookup.

  The same gate also discarded the chain when a question carried a time word: *who
  currently leads the team that owns the checkout service* is `temporal` first, and that
  row's multipliers zero the graph weight. `intent.is_relational` is the second reading
  the one label could not carry, and `HybridRetriever._weights` now honours it exactly as
  it already did for a caller who named the instant as an argument — the temporal row
  decides the other legs, `Explanation.intent` still says `temporal`, and the walk runs.
  A comparison frame stays out, as everywhere else the walk is opened.

  At the shipped `w_graph=0.0` nothing changes. With the leg on, more chained questions
  walk. On the full 2WikiMultihopQA dev set at k=12 the shipped-gate column moves from
  42.1% / 39.5% to 43.8% / 41.3% answer / chain recall on chained questions and from
  57.9% / 43.8% to 59.0% / 44.5% overall, with flat questions unchanged within a point
  (76.3% → 76.7% answer, 48.9% → 48.3% chain); `docs/BENCHMARKS.md` has the whole table
  and the one family that gives something up. `bench/multihop.py` is byte-identical
  before and after, because its questions already named their predicates in the stored
  form. Neither change moves the Agent Memory Benchmark's `multi_hop` row, and #129 says
  why: the bottleneck there is what consumes a retrieved pair, not whether the pair is
  retrieved.

- **`README.md`'s *Quickstart* is two columns: run it yourself, or use the hosted service
  at memvara.dev.** The README described the hosted product in one cell of an *Other ways
  in* table below the fold, which understated it — the hosted path is the one that needs
  no install, no key and no Python at all.

  The left column is `pip install memvara` and a SQLite file you own, plus `memvara-mcp`
  as a local server. The right column leads with the MCP address,
  `https://console.aurora-notes.dev/mcp`, approved once in a browser over OAuth so the client holds
  a revocable grant rather than a stored secret; then the Claude Code plugin, which wires
  that same URL and the skill in one step; then `pip install 'memvara[cloud]'` and
  `Memvara(api_key=…)` for your own code, with `/v1` and a bearer key for anyone not
  writing Python. It states the free tier — 9,000 memories and one project, held rather
  than granted monthly, plus 2,000 recalls a month that do refill, and a refusal naming
  the next plan rather than a surprise bill — read off `memvara.dev/pricing` as rendered,
  not off the source that generates it.

  *Other ways in* is removed because both columns now say what it said, at greater length
  and in the right place: its editor cell is the hosted plugin, its `memvara-mcp` cell is
  self-serve, and its hosted-client cell is hosted. The safety property that cell carried
  — a bare `Memvara()` never becomes remote, because the dispatch reads the explicit
  argument and never the environment — is kept, in the hosted column.

  **Two things were wrong and are corrected by the move.** The editor plugin was presented
  as a local option; it wires `https://console.aurora-notes.dev/mcp`, and its own marketplace entry
  calls it "Hosted MCP plus the skill for using it". And the client list pointed at
  `memvara.dev/docs/agents`, a retired URL that redirects to `/docs/cloud` — so a reader
  after a *local* editor one-liner was sent to the hosted client list. The columns now
  point at `/docs/self-hosted` and `/docs/cloud` respectively.

- **The top of `README.md` is a landing page, so a reader can decide inside the first
  screen.** A navigation row under the badges links the demo, the quickstart, the
  documentation index, PyPI, the site and the issue tracker. A five-row strip under
  `pip install memvara` names what the library does — bitemporal, deterministic,
  auditable, historical, LLM-light — one line each. *The problem* lost a third of its
  prose and gained a picture of the two designs side by side: values ranked by
  similarity, against values carrying the interval each held. It now closes by pointing
  at `docs/concepts/why-memvara.md` for the long version rather than telling that story
  twice, and says in one sentence that Memvara is neither a vector database nor a
  replacement for RAG, with a link to the section that explains where it does fit.

  *Use cases* moved above *Why Memvara* and opens on the coding-agent case, quoted from
  `examples/coding_agent.py`. A new test in `tests/test_docs.py` matches that block
  against what the program actually prints, so the quotation cannot go stale without the
  suite going red — three of its lines were already pinned by `tests/test_examples.py`,
  and the questions and spacing around them were not. *At a glance*,
  under *Architecture*, gives a reader who will not read the whole file the nine
  implementation facts in a table: the unit of memory, the two axes, how a conflict is
  decided, what provenance holds, how retrieval scores, the store, the dependency, where
  a model is and is not involved, and the Python floor.

  No section was removed and no claim was softened. The one thing deleted is a
  duplication this change created: the *Coding agents* row in the use-case table, which
  the new lede above it now says at greater length.

  Three rows of the new strip were checked against the code and tightened before they
  shipped. *Historical* said "every read" takes the three time keywords; `recall()`,
  `get()` and `since()` take none of them, deliberately — `recall()`'s docstring says why
  — and `ask()` spells it `at=`, so the row now names the eight reads that do. *Auditable*
  said every claim keeps the episodes it came from, which is not true of a `remember()`
  called without `sources=`, as the block at the top of the file is; it now says a claim
  carries the episodes cited for it. *LLM-light* said `add()` batches what survives into
  one call, and a surface form the registry has not seen costs a second for predicate
  acquisition; it now says one *extraction* call, which is the one being counted.

- **`tests/test_docs.py` checks the README's links back into its own headings.** The
  navigation row is three of them, spelled absolutely because this file is also the PyPI
  project description — which put them between the two guards that existed:
  `test_doc_links` skips an absolute URL by design, and `test_docs`'s pattern for a link
  into this repository requires a `/blob/main/` path these do not have. GitHub answers an
  unknown fragment with the page and no scroll, so a renamed heading breaks the first
  thing a reader clicks and nothing anywhere goes red.

- **`README.md` is rewritten for a developer arriving from a search result.** It opens
  with the claim, the three-answer example and `pip install memvara` above the fold, then
  the problem, the demo, the quickstart, and one section each for the three things that
  distinguish this library — the two clocks, contradiction resolution without a model, and
  provenance — followed by an architecture diagram, the use cases, the integration table
  and a RAG comparison. The mem0 comparison and *Development* are kept as they were,
  because they were the parts already doing their job. Nothing was softened: the
  qualifiers on every measured number are still attached to it. *Honest limitations* was
  kept intact too and has since moved to its own page — see the entry below.

- **`tests/test_doc_links.py` walks `docs/` and `examples/` recursively.** It globbed
  `docs/*.md`, which was correct while every document sat directly in `docs/` and silently
  stopped covering anything the moment a subdirectory existed. A guard that quietly narrows
  is worse than one that was never written, because the suite still reports it as passing.


- **`memory_add`'s `role` now says what it decides, and the skill stops calling the tool
  inert.** The skill said prose handed to `memory_add` was often accepted and not stored.
  True of the model tier, false of the write, and a reader who concludes the tool is inert
  stops thinking about what they hand it. The deterministic matcher runs on every
  `role="user"` turn whatever `MEMVARA_LLM` is, searches rather than anchors, and removes
  quotation marks before matching, so a first-person statement quoted inside a log, a
  docstring or a pasted document cannot be told from one the person wrote — and it lands at
  0.95, above `AUTHORITY_SHARE` against a value they stated outright. On 2026-08-26 a
  pasted log quoting `write/fast.py`'s own docstring wrote four claims and replaced a real
  stored name; nothing raised, because a matched write is an ordinary successful write.
  The mechanism now lives in the `role` description, which every MCP caller loads, and in
  `Memvara.add`'s docstring and `docs/API.md` for the library and REST surfaces, which the
  first draft of this change left out. It says three things it did not before: that a
  configured model reads the same `user` turn for anything else in the vocabulary; that
  `system` stops extraction but not near-duplicate reinforcement, which runs at every role
  and can still attach a pasted turn to an existing claim as a source; and that `assistant`
  is declined by the gate exactly as `system` is, so the old "stored but trusted less" was
  describing a mechanism that does not exist. The skill keeps only what no description can
  reach: whose voice the text is, that one call carries one role so a mixed turn takes two,
  and that a note invented this way held at no instant — `memory_forget` takes it back,
  `memory_end` would record a change that never happened. No behaviour change: `role` has
  accepted these three values since the rename.

- **The skill now tells an agent to close a note its own work disproved.** The
  correction sequence opened "when they say a memory is wrong", so every path through it
  was gated on the person raising it — and the commoner case is that nobody does: a note
  comes back in recall, the turn's own work makes it false, and nothing notices. The
  person cannot see the store and the next session reads the same note and believes it.
  Measured on a live store on 2026-08-30: six claims closed by hand in one sitting, five
  stale by mechanism rather than by anyone's mistake, one stale for four days *with its
  own closing instruction stored beside it* — naming the claim id and the right verb, at
  confidence 1.0. Knowing how to close a claim was never the gap.

  Prose only, and deliberately not a tool or a poller. `recall(with_ids=True)` already
  exists and `server/tools.py` deliberately does not pass it, because an agent that needs
  a handle is sent to `memory_search`; the missing piece was the instruction to go and get
  one, plus the reminder to check a claim against the thing it describes rather than
  against another note in the same store.

### Fixed

- **`bench/hosted.py --db PATH` could not open the store it exists to measure.**
  `_open_store` built `Memvara(path)` with no `embedder=`, so it took
  `default_embedder()` — a 384-dimensional sentence-transformers model wherever
  `memvara[local-embed]` is installed. Against a store written by the
  384-dimensional fallback that is `EmbedderMismatchError` before the first probe
  runs, which is what the tool's own documented local invocation did on a real
  store.

  It now opens with the embedder that *wrote* the store, read back from the
  fingerprint the library records beside the file. A hashing embedder is
  reconstructed from its recorded name — `hashing:<dim>:<lo>-<hi>` carries every
  parameter of its vector space — and the reconstruction is checked against
  `fingerprint_of` rather than trusted. The record binds only while the store holds
  vectors, which is the condition `Memvara._check_embedder` skips its own
  compatibility check on: a sidecar outliving its store must not refuse an empty
  store, nor silently open a new one at a stale dimension. A store with nothing on
  record, or nothing binding, still takes the library default, unchanged. Anything else is opened only when
  `default_embedder()` is itself what wrote the store, so the sentence-transformers
  case keeps working, and is otherwise refused by name: a `local:MODEL` fingerprint
  names a model but building one would mean this bench deciding to import torch and
  fetch weights on somebody's behalf, and at equal width a wrong embedder raises
  nothing while every score compares unrelated vector spaces.

  No test caught it because every test in `tests/test_bench_hosted.py` injects
  `mem=`, leaving the store-opening path — the one piece of the tool that only runs
  in production — with no guard at all. Three now exercise `_open_store` against
  real stores under `tmp_path`.

- **`bench/hosted.py --db PATH` read the wrong scope, and said nothing about it.**
  `_open_store` built its `Memvara` with no scope, so it opened at
  `tenant="default"`. Against a real store whose claims all live under a named
  tenant, the tool's own documented invocation exited 0 and printed nothing at all
  — `--draft` emitted no rows and the fingerprint recorded `claims: 0`, which is
  byte-for-byte what a genuinely empty store prints. A wrongly-scoped store and an
  empty one were indistinguishable in the output.

  `--tenant` and `--user` now say which scope to read at, and the ambiguity is
  closed from the other side too: a `--db` run that can see no claims while the
  file itself holds live ones says so, naming both numbers and the scope it read
  at. The whole-file count comes from the unfiltered `SQLiteStore.stats(None)`, so
  the question is put only to a local store — unfiltered counts disclose how much
  data other tenants hold, and `RemoteMemvara` talks to a shared server. The
  warning goes to **stderr**: `--draft` and the seeding phases write JSONL to
  stdout and a person redirects that into a probe file, so a warning on stdout
  would corrupt the file it exists to help them build. The exit code is unchanged
  — this tool has no pass/fail status.

  Both numbers are *live* claims. `count()` resolves its states through
  `resolve_states(None, None)`, which is `("live",)`, so the whole-file figure is
  `live_claims` and not `claims` — the latter counts every row in the table,
  retired and ended included, and comparing against it fires on a store whose
  facts are all at the right tenant but retired, advising a re-scope that cannot
  help. Both figures compile from the same `base.state_predicate` at the same one
  state, so they line up by construction; measured across retired, superseded,
  ended and not-yet-valid claims, `count()` and `live_claims` agreed on every one
  while `claims` did not. A backend whose `stats` predates `live_claims` gets
  silence rather than a fallback to `claims`, which would reinstate the false
  positive on exactly the backends nobody tests.

  `--tenant` is refused without `--db` rather than accepted and ignored. The
  parameter exists on `RemoteMemvara` and is never sent, because the facade
  resolves the tenant from the bearer token, so forwarding it would have moved
  what a run records about itself without moving what it read. `--user` is a real
  narrowing and applies to both routes. No `--agent` or `--session` was added:
  nothing has asked for them, and a flag that exists only for symmetry is a
  surface to keep working for no reader.

  The run fingerprint records the scope alongside the claim count, embedder and
  surface, and `--compare`'s drift banner covers the two new keys the same way:
  two runs at different scopes read two different populations out of one file, and
  their deltas are not a before/after. A result file written before those keys
  existed records neither, so comparing one against a newer file warns
  `tenant None -> ...` — a true statement about what the earlier run failed to
  record, and the conservative direction for a warning whose job is to say these
  two may not be comparable.

  Found the same way as the defect above, by running the shipped tool against a
  real store, which no test does. Eight tests now cover the scope, each proven able
  to fail by breaking what it watches.

- **`CachedEmbedder.encode` raised `KeyError` on a batch larger than the cache**, on keys
  it had written itself moments earlier. Once the cache is full each insert evicts the
  oldest entry, and within a single call the oldest entries are that same call's — so a
  batch of more than `max_items` distinct texts evicted its own early results before the
  final read-back, and a batch mixing cache hits with enough new texts evicted the hits
  too. Either way the row was still owed to the caller.

  The threshold is *distinct* texts rather than list length, so duplicates masked it
  entirely: a fixture that was half repeats worked at 48k and the same code crashed at
  100k. Shipped paths were mostly safe — `reembed` batches at 256 — and it bit bulk
  callers: a migration, an import, a benchmark harness.

  Every row a call has to return is now captured before any eviction can run. Eviction
  behaviour, cache bounds and the hit/miss counters are unchanged.

- **A long run of reinforcements could fail with `database disk image is malformed`, on a
  store that was never damaged.** `put_claim` deleted and re-inserted the claim's row in
  `claims_fts` on every write — including the overwhelmingly common one where the text had
  not changed and the rewrite reproduced exactly what was already indexed. FTS5's
  `secure-delete`, on for `claims_fts` since the v7 migration and so on for every store
  this library has written since, makes such a delete rewrite the doclist inside existing
  segment pages rather than append a marker. Accumulate enough of them inside one
  uncommitted transaction and FTS5 raises `SQLITE_CORRUPT_VTAB`, which reaches Python
  under that message.

  Nothing is wrong with the file, and the error names the wrong thing. At the instant of
  failure `PRAGMA integrity_check` returns `ok` on any other connection, the committed
  index passes FTS5's own integrity-check, and a `rollback()` clears the state outright:
  what goes inconsistent is the pending index inside the open transaction, which is also
  why a page-level check could never have caught it.

  `put_claim` now reads `text` alongside `rowid` and `sources` in the SELECT it was
  already running, and rewrites the FTS row only when the text has actually moved. The
  read has to happen before the upsert, which sets every column including `text` — after
  it, the stored and incoming values are equal every time and the skip would swallow real
  changes. Measured against a store that reproduces the failure: 19,420 of 19,420 rewrites
  in the first transaction were of unchanged text, and the run now gets past the write it
  used to die on.
- **Twelve links still pointed at `/docs/agents`, and one of them was a real 404.**
  `memvara.dev/docs/agents` is retired; it 301s to `/docs/cloud`, so eleven of the twelve
  were working links costing a reader an extra hop. The twelfth was not: the tool
  description in `memvara/server/mcp.py` sent an agent to
  `memvara.dev/docs/agents/skill`, which has no redirect entry and no route, and the
  Worker's asset binding runs `not_found_handling: "none"` — so it answers 404. That is
  the one that mattered, because the reader is an agent following a pointer at runtime
  and it has no second way to find the page. It now names `/docs/cloud`, which is a live
  page that describes the skill and the plugin that ships it.

  The other eleven are the `homepage` field of all seven plugin manifests — the three
  root `marketplace.json` files and the four `plugin.json` files under `plugin/` — plus
  `plugin/README.md`, `npm/memvara/README.md`, and the packaged skill's
  `references/hosted-mcp.md` with its mirror. `README.md`'s client list was moved to
  `/docs/cloud` in an earlier entry above; these were the copies that move did not reach.

- **The packaged skill said a hosted OAuth grant lasts 90 days. It lasts ten years.**
  `DEFAULT_OAUTH_REFRESH_TTL` is `timedelta(days=3650)`. The 90-day figure was corrected
  in `docs/integrations/mcp.md` and left standing in five other files:
  `memvara/skills/memvara/SKILL.md`, that skill's `references/hosted-mcp.md`, both of
  their mirrors under `plugin/skills/`, and `plugin/README.md`. The skill is the
  expensive one — it is vendored by sha into seven downstream repositories, and it is
  read by an agent that cannot go and check.

  **The number dragged an inverted instruction behind it**, which is the part worth
  reading twice. At 90 days, *"a forgotten connector does not stay authorized forever"*
  is true and "open the approval page and click Allow again" is something a reader will
  need to do. At ten years both are wrong, and the second sends somebody to re-approve a
  grant that never lapsed. All three files now say the grant lasts until you revoke it,
  or ten years, whichever comes first, and that it does not lapse on its own — so a
  connector you stop using stays authorized until somebody revokes it in the console.

  `tests/test_docs.py` gains a third `RETIRED_WORDINGS` entry so the figure cannot come
  back. Its pattern tolerates the markup and the line break the live copies actually had
  — `lasts **90 days**` and `It lasts\n90 days` both match — and it leaves alone the
  unrelated 90-day spans elsewhere in the repository, such as the decay half-life in
  `memvara/retrieve/scoring.py`.

- **Two more copies of "every read takes the same three time keywords".**
  `docs/concepts/bitemporal-memory.md` now names the eight reads that do take them and
  the three that do not — and its heading, *The three reads*, is now *The three time
  keywords*, which is what the section is actually about and no longer a number
  contradicting the sentence under it. `docs/API.md` said "every read below takes" over a
  listing that includes `recall`, `get` and `since` and annotates each four lines later
  as taking no `T=`, a page contradicting itself within a screen; it now says that a read
  shown with `T=` takes them and a read shown without one takes no time keyword at all.

- **`CONTRIBUTING.md` gave the suite as 3,539 tests where the README gives 4,044**, for
  the identical command. One claim, two files, one of them updated — the failure this
  guard was written to stop, found inside the commit that added it. Neither pattern in
  `RETIRED_WORDINGS` catches it, and neither should: a stale number is not a wording, and
  a guard that pretended to cover it would be the reassurance without the check.

- **`docs/concepts/temporal-retrieval.md` said "Every read takes the same three time
  keywords".** The third copy of a claim corrected twice already: `recall()`, `get()` and
  `since()` take none of them and `ask()` spells it `at=`, so a reader following the
  general form gets a `TypeError`. It now says eight, which is the number that do. The
  guard added above is what found it.

- **`docs/integrations/mcp.md` said a hosted OAuth grant is "good for 90 days".** It is
  ten years, or until you revoke it. `memvara-cloud`'s `control/store.py` sets
  `DEFAULT_OAUTH_REFRESH_TTL = timedelta(days=3650)`, and no 90-day TTL exists anywhere in
  that service — the session is 14 days, the device grant 15 minutes, the access token an
  hour, and the only 90-day numbers are job and governance retention, which are not this.
  The page understated the grant by about 40x, in the direction that costs a reader work:
  somebody reading it re-approves every quarter for no reason. `memvara.dev` has said ten
  years all along, so the site and the backend agreed with each other and this file
  disagreed with both.

- **The same paragraph sent readers to `memvara.dev/docs/agents`**, a retired URL that
  redirects to `/docs/cloud`, and listed five clients where there are nine. Both are
  corrected, and this file is where it matters most now: the README's new *Quickstart*
  links here directly.

- **The README and `docs/FAQ.md` said `add()` batches what survives into "a single
  call".** It is a single *extraction* call. A predicate the registry has not seen before
  costs a second one for acquisition, and `WriteReceipt.llm_calls` counts both — so the
  sentence understated the cost of the first write to a novel vocabulary, which is
  exactly the write somebody measures. The FAQ copy is the one that mattered most: it sat
  four lines above that page's own promise that "`WriteReceipt.llm_calls` reports the
  cost, so the claim is checkable", which invites a reader to go and check it and then
  find two.

- **The README's *Temporal memory* section said "every read takes all three".** The list
  of eight that follows it was right; the sentence introducing them was not. `recall()`,
  `get()` and `since()` take none of the time keywords, and `ask()` spells it `at=`, so a
  reader acting on the general form gets a `TypeError`. It now says eight, and names the
  three reads that are not among them.

- **`examples/coding_agent.py` printed its timeline one column out of true.** The value
  field was padded to 27 and `OAuth 2.0 client credentials` is 28 characters, so the
  longer row's date started a character to the right of the shorter one's. Widened to 28.
  The output was always correct and never lined up; it is quoted in the README now, which
  is what made a cosmetic defect worth a commit.

- **Eight more places in the library said the same thing, and they are corrected too.**
  `memvara/integrations/__init__.py`, `langgraph.py`, `langchain.py`, `llamaindex.py` and
  `tests/test_integrations_langgraph.py` described contradiction resolution as retiring
  the value it displaces. One of them is a tool description a model reads at runtime
  (`llamaindex`'s memory-block `description`), which is the category where imprecision
  costs most; it now uses the phrasing `langchain.py` already had, "contradictions
  already resolved", which is both accurate and the word a test pins. Three docstrings in
  `tests/test_integrations.py` said the same thing, one of them contradicting the CrewAI
  adapter's own "Ended rather than retired" two files away. No behaviour changed; the code was always right and only the prose was
  wrong. `test_a_changed_field_supersedes_only_itself_and_leaves_the_others_alone` now
  asserts `state == "ended"` and `invalidated_at is None`, so the distinction is a tested
  property rather than a described one — it asserted the supersession pointer but never
  which clock closed, which is exactly the gap the wrong word lived in.

- **Six places said a superseded fact is *retired*. It is *ended*.** That is the
  distinction this repository treats as the product, and the wrong word records a false
  reason for a change that nothing downstream can detect. The README's feature table,
  `examples/coding_agent.py`, `examples/README.md`, `docs/integrations/frameworks.md`,
  `docs/guides/coding-agents.md` and `docs/ROADMAP.md` all now say *ended*. Two of those
  were pre-existing rather than new. The LangGraph section gained the distinction it was
  eliding: a field whose **value changes** is an ordinary supersession and is stamped
  `ended`, while a field that **disappears** from the item is `delete()`d and so is
  `retired`, with no `invalidated_by` because nothing replaced it — verified against
  `_write_field` and `_apply_put` rather than against the prose around them.

- **`docs/README.md` said the FAQ had ten questions; it has eleven.** The changelog's own
  page count double-counted `docs/README.md` and `docs/FAQ.md` as being under the five
  subdirectories, where thirteen pages sit.

- **The README's hero block showed `mem.get_all()  # -> ['New York']`.** It returns
  `Claim` objects; every other block in the file writes `[c.object for c in …]`. The one
  snippet a reader meets first was the one that would not have done what it showed.

- **The Development section's closing paragraph duplicated the new Contributing section**
  eight lines below it.

- **`docs/getting-started/first-memory.md` did not run.** Rewritten so it does, with every
  printed value taken from a real run: the stores are in-memory so a section that says it
  starts fresh genuinely does, the three corrections are shown as alternatives from one
  starting state rather than as a sequence that closes the slot on the first, and the page
  now says what `at=` earlier than a claim's own `valid_from` does — `valid_to` clamps
  forward to `valid_from`, giving a zero-length interval that answers at no instant, with
  nothing raised.

- **Two architecture diagrams named a method that does not exist.** `README.md` and
  `docs/reference/architecture.md` both listed `end` on the `Memvara` facade. There is no
  `Memvara.end`; ending a fact is `forget(close="ended")` or `delete(close="ended")`. Both
  diagrams now name `erase`, and `test_every_method_the_architecture_diagram_names_exists`
  reads the facade node out of each diagram and asserts every method in it is real, so a
  picture that grows a method the class does not have fails.

- **Two new guards did not guard.** `test_the_readme_names_no_repository_path_relatively`
  inspected raw-HTML `href=` only, so an ordinary relative markdown link — the commoner way
  to write that mistake — passed it and passed `test_doc_links`, whose "does this resolve"
  question a relative path answers correctly from the repository root and wrongly from
  pypi.org. And `test_every_example_is_listed_in_the_examples_index` fell back to
  `script.parent.name`, which is `examples` for anything at the top level and appears
  throughout the index, so it passed for every conceivable file. Both now fail on the case
  they are named for.

- **`test_examples.py`'s `run()` promised an environment it did not build.** Its docstring
  said "no `PYTHONPATH`" while the subprocess inherited it, so on a machine exporting
  `PYTHONPATH=.` — which `bench/` and `demo/` both need — the examples would have been
  tested against the checkout rather than the installed package. It now passes an explicit
  `env` with `PYTHONPATH` removed.

- **The `pyproject.toml` hand parser mis-read comments.** Once arrays could span lines, a
  comment line whose prose ended in `]` closed the array early and an inline comment after
  an entry became an entry — both producing a silently wrong table rather than an error, on
  3.10, which is the interpreter where the `tomllib` agreement test skips. Comment
  stripping is now quote-aware, and a second agreement test — against a fixture holding a
  bracket-ending comment, an inline comment and a `#` inside a string, none of which
  `pyproject.toml` contains — pins it. Without that fixture the new code path was
  unexercised on 3.11+ and skipped entirely on 3.10, which is the interpreter the hand
  parser exists for.

- **`examples/temporal_memory.py` claimed a test that does not exist.** Its docstring said
  the output matches `examples/README.md` line for line and that the suite asserts it;
  the index holds no transcript and nothing compared them. It now states what is actually
  asserted.

- **A `### Fixed` heading was inserted above two pre-existing `Unreleased` entries**,
  silently reclassifying a behaviour change as a fix. Moved below them.

- **`docs/DESIGN.md` printed an `Explanation.summary()` the code no longer produces.** The
  line was missing `raw=` and `intent=`, both of which the retriever has emitted for some
  time. Replaced with a real one, reproduced from a store the surrounding example
  describes, plus a sentence on why the arrow points at the normalised score rather than
  at `raw`.

### Documentation

- **The comment justifying `listChanged: false` claimed something true only of stdio.**
  `MemvaraMCPServer._initialize` (`memvara/server/mcp.py`) says the tool set "never
  changes while the process lives," which is honest for a stdio client — it spawns the
  process and dies with it, so the promise and the client's connection have the same
  lifetime. A hosted deployment reuses this same class per request behind one long-lived
  client connection instead, so a client there can outlive many processes across a
  redeploy that adds a tool, and sits on a stale `tools/list` with no signal that
  anything changed. Nothing in this repository was wrong — the hosted transport and its
  own reasoning about the missing notification channel live in `memvara-cloud` — but the
  comment here read as a blanket guarantee rather than one scoped to stdio, which is
  exactly the gap `memvara/memvara#94` traces back to it. The comment now says which
  transport the promise is true of, and names the file to change first if this class
  ever grows a hosted-aware caller.

  `docs/integrations/mcp.md` now says the same thing where the people affected are
  actually reading — under the tool table, since a missing tool is the symptom — and
  `docs/RELEASING.md` asks any release that adds or renames a tool to carry one line
  saying connected sessions keep the old list until they reconnect. The comment fix
  alone would have reached contributors and nobody else; a hosted user in a long-lived
  editor session is the case #94 measures, and they do not read source comments.

## [0.9.0] — 2026-08-30

### Added

- **`Memvara(api_key=...)` returns a client for a hosted deployment.** `RemoteMemvara`
  serves the library's own read and write surface out of the `/v1` API instead of a local
  store, and hydrates every response into the same `Claim`, `Episode` and `WriteReceipt`
  dataclasses, so calling code cannot tell which it holds. `Memvara.connect()` is the same
  client using whatever credentials are around — `MEMVARA_API_KEY`, then the file
  `memvara-mcp login` writes. Install `httpx` with it: `pip install "memvara[cloud]"`.

  **A bare `Memvara()` never becomes remote.** Dispatch keys on the explicit `api_key=` or
  `base_url=` argument and never on the environment, so a script that has always written
  to a local file cannot start posting to a hosted store because somebody ran
  `memvara-mcp login` on that machine. The environment supplies the *value*, once the
  caller has asked for remote.

  Two behaviour differences from the local engine, both deliberate and both documented in
  `docs/API.md`: `consolidate()` returns a job handle rather than per-operation counts,
  because the endpoint answers 202 before the pass starts, and there is no
  `prove_erased()`, because `erase()` returns its per-table evidence itself. Arguments the
  API cannot honour are absent rather than ignored — `recall()` has no `with_ids`, and
  raises on a `budget` it cannot enforce.

  Naming a local subsystem alongside a credential is a `TypeError`, not a silent no-op:
  `path=`, `store=`, `embedder=`, `llm=`, `registry=` and `reembed=True` all describe an
  engine that runs server-side.

  **Three attempts per call, and the wait between them is bounded.** A call is retried on
  an error the deployment marked retryable, on a 429 — including one an edge proxy returned
  with no envelope, which is classified from the status rather than falling through to
  `InvalidRequest` — and on a connect-phase failure that never reached the server. A
  `Retry-After` is waited for as asked up to thirty seconds; a longer one raises
  `RateLimited` immediately, carrying the server's own number on `retry_after`, instead of
  blocking the call — or, on `AsyncRemoteMemvara`, the event loop — for as long as the
  header says. Whether an hour is an acceptable wait is the caller's decision to make.

- **`AsyncRemoteMemvara`: the hosted client, awaited, on a real async transport.**
  Importable as `from memvara import AsyncRemoteMemvara`, same as `RemoteMemvara`. Every
  method on `RemoteMemvara` has an `async def` twin of the same name taking the same
  arguments, plus `aclose()`, `__aenter__` and `__aexit__`. It does not use
  `memvara.aio`'s `asyncio.to_thread` wrapper — `httpx.AsyncClient` already speaks `/v1`
  without blocking a thread to do it, and there is no engine underneath the transport for
  coroutine-colouring to propagate through, so wrapping the blocking client in a thread
  would only be worse. See `memvara/aio.py`'s module docstring for where that module's
  own async argument stops applying.

- **`MEMVARA_MODE=cloud` starts a server instead of refusing to.** `memvara-mcp` in cloud
  mode now builds a `RemoteMemvara` — a client of the `/v1` facade — and serves the same
  fourteen tools from a hosted deployment. It reads `MEMVARA_API_KEY`, or the credential
  `memvara-mcp login` wrote, exactly as `ServerConfig.from_env` already did. Needs `httpx`:
  `pip install "memvara[cloud]"`.

  **The engine is still never run against a remote store**, which is what the old refusal
  protected and is not being overturned. `docs/OPEN-CORE.md` records why, and the guard
  that enforced it — `config.cloud_gap()`, a set difference over `RemoteStore.WIRED` — has
  been **deleted**, along with `_ENGINE_NEEDS` and `_CLOUD_NOT_WIRED`. It was built to
  empty out on its own the day the facade grew the low-level endpoints; that day does not
  arrive under this design, because cloud mode bypasses the `Store` seam rather than
  completing it, and a dead gate left in place reads as a live one. The test that guarded
  it was replaced rather than removed: `test_no_cloud_path_anywhere_constructs_an_engine_
  over_a_remote_store` reads `config.py`'s syntax and fails if a `RemoteStore` import or a
  `store=` argument returns.

  **`MEMVARA_LLM` and `MEMVARA_EMBEDDER` are now refused under cloud mode** when set to
  anything but their defaults. Extraction and embedding run inside the deployment, so this
  process would read the setting and never use it — and an operator who set
  `MEMVARA_LLM=anthropic`, saw a server start and believed their writes were being
  extracted has been told something false by a program that stayed silent. The error names
  the variable. `memory_stats` reports the deployment's own answer.

  **A read-only API key hides the write tools, and `memory_stats` reports the deployment's
  own extractor.** The server reads `GET /v1/stats` once at startup, through the new
  `RemoteMemvara.service()`. Without it a cloud server started with a read-only credential
  listed every write tool and the deployment refused them mid-conversation as a 403 — to a
  model that cannot act on it, which is the failure shape the old refusal existed to
  prevent, one layer along. `MEMVARA_READ_ONLY` and the credential are **OR-ed, never
  overridden**: a server configured read-only stays read-only whatever the token allows,
  and the credential can only narrow. Any failure of that one call degrades to the
  previous behaviour — `extractor` reports `unknown`, `read_only` falls back to the
  environment — so a deployment that is briefly down does not stop the server starting.

- **`RemoteMemvara.service()` and `AsyncRemoteMemvara.service()`.** The `GET /v1/stats`
  envelope whole — `{scope, visible, tenant_counts, extractor, read_only}` — beside
  `stats()`, which keeps returning `tenant_counts` alone so that `stats()["claims"]` is a
  number against either engine. Both take `attempts=` and `timeout=`, which override the
  client's own for one call: a startup probe wants an answer in seconds or not at all, and
  the client's three attempts at a thirty-second timeout plus backoff is about ninety
  seconds of silent startup before a hanging deployment reaches the safe default. The two
  overrides are on `HttpClient.request` and `AsyncHttpClient.request` for any caller with
  the same need; every other call leaves them unset and keeps the client's.

- **`memory_standing` is answered server-side against a hosted deployment.** The tool used
  to page every live memory in the scope and filter for procedural ones in Python — across
  the network, for a handful of rows, in the tool a session calls at startup.
  `GET /v1/standing` does the filter at the source. Local behaviour is unchanged: the local
  scoped view has no `standing()`, so it takes the same path it always did. One divergence,
  in the last line of the reply rather than in the facts — the endpoint caps at `k` and
  reports no total, so the "(N more not shown)" hint does not appear against a hosted
  deployment.

### Changed

- **`memvara-mcp init --mode cloud` refuses on a missing `httpx` rather than on an unwired
  store.** The reason a cloud server could not start has changed, so the gate did.
  `init` writes a config it never launches, so it and the server have to answer the same
  question the same way or the disagreement is silent — that was the point of
  `cloud_gap()` and it is the point of this.

- **The predicate fold note is read off the claim the store wrote back, not off a
  registry.** `memory_remember`, `memory_forget` and `memory_end` each say when the
  predicate acted on is not the one asked for — `uses_tool` held as `prefers_tool`. That
  answer came from `Memvara.registry`, which a hosted deployment does not have, so all
  three write tools raised `AttributeError` under `MEMVARA_MODE=cloud`. Every claim these
  tools already hold carries the canonical predicate, so comparing it against the caller's
  own spelling is exact on both engines — and is the stronger statement of the two, being
  what the store did rather than what a registry says it would do.

  **One sentence was dropped and its absence is a decision.** The note used to add, on a
  write folding onto a single-valued predicate, that the slot now keeps one value where an
  unseen predicate would have accumulated. Cardinality is a property of the predicate's
  spec and nothing on the wire carries it. Restoring it needs the deployment to answer for
  its own vocabulary. `_fold_note`'s docstring and
  `test_the_fold_note_no_longer_says_what_the_fold_did_to_the_cardinality` both say so, so
  the loss is visible rather than quiet.

- **`ToolContext.memory` is typed `MemoryAPI` rather than `ScopedMemvara`.** A protocol in
  `memvara/server/memory_api.py` declaring the nineteen members `tools.py` calls, which
  both `ScopedMemvara` and `ScopedRemoteMemvara` satisfy — this is what lets one tool table
  serve either engine. The security property is unchanged and now stated as a property
  rather than a class: scope is bound once at construction, so a handler has no argument
  and no attribute with which to address another tenant. The remote view holds it twice
  over, since the deployment resolves the tenant from the bearer token rather than from
  anything a request can name.

- **`RemoteMemvara.search` and `ScopedRemoteMemvara.search` carry the same three overloads
  `Memvara.search` has.** Without them the identical expression typed as `list[Retrieved]`
  against a hosted deployment and `list[Result]` locally, so code reading `.claim` off a
  row type-checked against one engine and not the other. No runtime behaviour changes.

- **`RemoteStore` raises on a null `valid_from` or `recorded_at` instead of substituting
  the current time.** Both are declared required and non-nullable on the wire model, so a
  null in either is the server disagreeing with its own schema. The old fallback was
  `datetime.now()`, which is *naive*: the `Claim` came back carrying one naive instant
  among aware ones, looked well-formed, and made `Claim.is_live()` raise
  `TypeError: can't compare offset-naive and offset-aware datetimes` — a call nowhere near
  the response that caused it. `RemoteMemvara` already raises here
  (`remote/hydrate.py:_required_dt`); the two decode one wire model and must not disagree
  about a malformed response. No working deployment reaches this: it needs a response that
  violates the schema `/v1` publishes.

### Fixed

- **`RemoteStore.get_claim()` and `get_claims()` no longer raise on Python 3.10.** They
  parsed the facade's instants with a bare `datetime.fromisoformat`, which did not accept
  a trailing `Z` before 3.11 — and `/v1` renders every instant in exactly that form. So
  every memory read through a `RemoteStore` raised `ValueError` on the oldest interpreter
  `requires-python` claims to support, while working on 3.11 and later. A trailing `Z` is
  now rewritten to `+00:00` before parsing, matching `remote/hydrate.py`,
  `server/tools.py` and both importers in `compat/`.

  The tests could not see it: their fixtures spelled instants `+00:00`, which is what
  `datetime.isoformat()` produces and not what the server sends. They now carry the `Z`,
  and one test patches in a parser that rejects `Z` so the guard fails on every
  interpreter rather than only on the one leg of the matrix where the bug was real.

## [0.8.1] — 2026-08-27

### Added

- **`memory_standing` and `memory_since` say which rows a machine derived.** 0.8.0 gave
  `recall()` a per-row `(inferred)` marker; the tools that render through `_delta_lines`
  carried none, so the marker reached a ranked per-turn excerpt and not the enumerated set
  a client reads at session start — the surface where "which of these did a machine write"
  is actually the question. `memory_standing` already ordered stated rules above inferred
  ones by confidence, but ordering tells a reader the list is sorted without telling them
  where the boundary falls; in a block of twenty-odd rows the twelfth is unknowable.

  The marker is a bracket field, `[id=… procedural live inferred]`, not a suffix. That row
  format puts metadata first and the untrusted span last precisely so nothing trusted can
  follow text a claim could impersonate; `recall()` can suffix its rows because they carry
  no metadata at all. Note the bracket was already variable-width — `_state` appends an
  instant for `ended` and `retired` — so a consumer pinning a field count was already
  wrong for those rows. Read it as a set of tokens.

- **The skill says what the `(inferred)` marker means.** The tools emit it and nothing
  told a reader what to do about it, which is worse than not marking at all: the reader
  either discounts every row or ignores the marker on all of them, the exact failure the
  per-row marker was added to end. `references/project-instructions.md` now says to treat
  a marked row as the weaker of two that disagree, never to quote one back as something
  the user stated, and to reach for `memory_why` to check it — plus the half that is easy
  to miss, that an unmarked row is not thereby the user's own words, only one no component
  claimed to have derived.

### Changed

- **The stated-versus-derived rule has one home, `core.is_derived`.** Lifted out of
  `Memvara._derived_suffix`, which now calls it, because two renderers read it and a rule
  restated in two places is a rule that will disagree with itself. That is not
  hypothetical: two agents reimplemented this predicate from prose on the same afternoon
  and both got it wrong in opposite directions — one used a substring test over the
  rendered `Derived by` line and silently classed a third extractor as user-stated, the
  other described it as "marked unless the extractor is api", which drops `""` and would
  mark every claim written before `extractor` existed. The unmarked set is the tuple
  `("", "api")`. The extractor's name is still never rendered.

## [npm 0.1.1] — 2026-08-26

The npm package versions independently of the Python one and ships on `npm-v*`. It is
recorded here because 0.0.2 and 0.1.0 are, and a history readable up to the point it
stopped being kept is worse than none.

### Fixed

- **The bridge's tool table was two short.** It listed the twelve tools of the deployment
  it was written against and had not gained `memory_ask` or `memory_standing`. The heading
  no longer states a count at all: what a hosted deployment serves is a property of that
  deployment, `tools/list` is the authority for a given day, and a number here is a second
  copy of a fact this package cannot check.

## [0.8.0] — 2026-08-26

### Fixed

- **`ask()` said "the same day" between two different dates.** The lag was counted by
  truncating the timedelta while `_when` renders whole days, so a two-hour gap across
  midnight produced `True since 2026-01-05, recorded 2026-01-06 the same day.` — two dates
  and a clause denying they differ, in the method whose subject is when things happened.
  `late` had already accepted the claim as lagging, so the filter and the sentence
  disagreed as well. Counted between the calendar dates the sentence prints.

- **`recall()` marks a note nobody stated.** Every row rendered as the same shape of line,
  so a fact the user stated outright and one a capture hook mined from an assistant's own
  prose arrived in a model's context indistinguishable. The block header asserts authority
  over the whole set and notes that some of it was inferred, which leaves a reader unable
  to tell *which* — so the qualifier either discounts every row or is ignored for all of
  them. A derived note now ends ` (inferred)`.

  **Keyed on provenance, not on a confidence floor.** This repository's position is that
  such constants do not survive a change in store size — `min_score` defaults to no floor
  for exactly that reason — and a threshold tuned on one store marks everything or nothing
  on another. Two things count as derived: a `derivation` other than `USER`, and an
  `extractor` other than `api`. The second is the one that bites, because `remember()`
  stamps `USER` whatever called it, so a hook writing through it looks exactly like the
  user speaking until you read the extractor.

  **Cost, measured rather than asserted.** Nothing is marked on a store of stated facts.
  On `demo/`'s corpus, where every fact was extracted from a support transcript, the
  structured arm's prompt goes from **430 to 440 tokens** — so the demo's size result moves
  from 5.7× to **5.6×** fewer tokens than the whole-transcript arm, restated in
  `docs/BENCHMARKS.md`, `demo/README.md` and `docs/ROADMAP.md`. A marker that also named
  the deriver was measured at 24% inflation and rejected; `memory_why` reports it on
  demand, and leaving the caller-supplied extractor out of the block removes an injection
  surface as well as the cost.

- **`ask()` rendered a single-valued slot holding two live values as a conjunction.**
  `user lives_in: Berlin, Lisbon.` — commas mean "all of these are true at once", which is
  right for a multi-valued predicate and false for one the schema says holds exactly one.

  It happens whenever `AUTHORITY_SHARE` refuses a displacement: a candidate worth less
  than half the incumbent is stored beside it rather than ending it, deliberately, because
  ending a true claim destroys information where keeping two only degrades ranking. That
  trade is right; what was missing is that the reader was never told a contest had
  happened. `ask()` now says which value holds the slot and which did not displace it,
  named by confidence — the axis the refusal was decided on:

  ```
  user lives_in: Berlin, Lisbon.
    Single-valued, so only one of those can be true. 'Berlin' (1.00) holds it;
    'Lisbon' (0.49) did not displace it.
  ```

  Multi-valued slots are untouched, where several live values are the design rather than a
  contest. `Reading` gains `single_valued`, a bool rather than the `Cardinality` it derives
  from because `schema` imports `types` and the enum cannot travel back the other way.

- **A claim filed under the wrong `memory_type` can now be corrected, and asking no longer
  reinforces the mistake.** Re-asserting a triple this store already holds is a
  re-observation, so it reinforces rather than forking the record — and the `memory_type`
  on that write was dropped. Correcting a filing therefore reported `already-known 1`, left
  the type alone, and *raised the claim's confidence*, making the wrong filing more
  strongly believed. The only route out was `forget()` and re-create, which records that
  the record was wrong when the content is right and only the filing was.

  `remember(..., memory_type=...)` now re-files the stored claim and the receipt says so,
  on `WriteReceipt.retyped` and in the `memory_remember` receipt over MCP. The move is
  stamped `meta["retyped_from"]`, mirroring `consolidate.promote_pass` — which has always
  reclassified a live claim in place, so the operation is not new, only the caller's route
  to it.

  This is not decoration: `memory_standing` returns `procedural` and nothing else, and
  clients inject that set at the top of every session, so a project fact misfiled as
  `procedural` is carried into every later conversation until it is corrected.

  **Only an asserted type moves a claim.** `remember()` with no `memory_type` takes the
  predicate's default, which is nobody's opinion, and extraction never reaches this path at
  all. Agents re-assert known facts constantly without a view about filing, so treating any
  difference as a correction would let the last writer win — and the last writer is usually
  the one who said nothing. `derivation` is left alone for the same reason: only the drawer
  moved, and where the fact came from is the more important of the two.

- **`ask()` attached one value's dates to a whole slot, in the method whose job is dating
  belief.** On a multi-valued predicate every live value is rendered as one sentence, and
  the provenance line beneath it named no value at all:

  ```
  user prefers: dark mode, tabs over spaces, no AI attribution.
    True since 2026-01-05, recorded 2026-01-06 — 1 days later.
  ```

  Three values, three different date pairs, one line reading as a statement about all
  three. On a production store it was thirteen values under a date pair roughly three
  weeks wrong for the one being audited. `why()` returned the right dates for each claim
  throughout, so the store held them and the renderer discarded them.

  **The selection was never the bug and has not changed.** `ask()` reports the widest gap
  between the two clocks in a slot, deliberately, because the value that waited longest to
  be recorded is the one worth surfacing. What was wrong is that the sentence claimed a
  scope it did not have. It now names the value when the slot holds more than one:

  ```
    'dark mode' is the widest gap here: true since 2026-01-05, recorded 2026-01-06 — 1 day later.
  ```

  A slot with a single value keeps the sentence it had, because there is nothing to
  disambiguate. Rendering only — no stored data was wrong and nothing needs migrating.

- **`— 1 days later`** is now `— 1 day later`. Same expression, and it was in the output
  of the method that exists to report dates.

## [0.7.0] — 2026-08-26

### Added

- **`split_entity` — one surface form that has been two different things.** The inverse of
  `EntityRegistry.learn_alias`, and the repair `backfill_entities` is for the other
  direction. Identity is a fold over the surface form and nothing else, so two people who
  share a name are one entity:

  ```
  John Smith works_at Acme    (2018)
  John Smith works_at Globex  (2026)
  → Acme ended, why(Globex).superseded == [Acme]
  ```

  A job change nobody wrote, reported by `history()` as a timeline and explained by
  `why()` with a supersession pointer — the same failure `entities.py` was built to fix on
  the *spelling* axis, arrived at from the other side.

  `split_entity(reconciler, scope, "John Smith", at)` re-stamps every claim before `at`
  onto a distinct identity, undoes the closures that crossed the boundary so both
  employments are live again, and leaves a dated `ENTITY_REKEY` record on each moved claim
  so `why()` can say why history changed. Retired claims move but are never *un*-retired:
  ending a claim is something the write path inferred from the fold, and retiring one is a
  caller saying it was never true. Those are counted in `retired_left` rather than silently
  kept. `dry_run=True` by default, for `backfill_entities`' reason.

  Two details decide whether it repairs what the operator was actually shown. The surface
  form is resolved through `EntityRegistry.probe_keys`, the same widening `history()`
  reads through, so a name an alias has already merged is found under every key its claims
  were written with rather than only under its own fold. And a crossing closure is matched
  whether or not it carries an `invalidated_by`: a *backdated* write — the 2018 job
  recorded after the 2026 one, which is what importing somebody's history looks like —
  takes the closure on itself in `Reconciler.apply`'s `newer` branch and names no
  successor at all. An end the caller wrote is left alone, because the fold had no part
  in it.

  **A repair and deliberately not a detector.** Nothing in the data separates "one person
  changed jobs after eight years" from "two people share a name" — not the gap, since
  `works_at` is `SLOW` and eight years is four half-lives of an ordinary job change; not
  provenance, confidence or predicate. A write-time signal would fire on every long-gap
  supersession, and noise in that position teaches a reader to ignore the notes that mean
  something. What a person knows, this records.
- **`MEMVARA_PREDICATES=decisions` — a vocabulary for what an agent writes about its own
  work.** Two predicates, `decided` and `observed`, both multi-valued, both `episodic`,
  differing on volatility: a decision is `static` because one made in March was made in
  March for ever, and an observation is `slow` because it is a reading of a world that
  moves.

  This is the answer to the agent-state brief's ask for `decision` and `observation` as
  **memory types**, and the answer is that they are vocabulary. `MemoryType` is persisted
  and hydrated with `MemoryType(value)`, so a fourth member is a `SCHEMA_VERSION` bump and
  a store older builds cannot open — a cost that recurs for the fifth. The only rule a new
  member would have to enter is a hardcoded `EPISODIC -> SEMANTIC` promotion, which a
  further value cannot join without becoming a policy table nothing needs; the two other
  places that read `memory_type` to decide something, the `memory_types=` filter and
  `memory_standing`'s procedural-only selection, take a new member or ignore it without
  changing at all. And `observation` is a statement
  about *where a claim came from*, which is `Derivation`, already recorded and already
  reported by `why()`.

  The predicates were chosen from a measurement rather than from the taxonomy:
  `docs/ROADMAP.md` records a production store with **95% of its claims on undeclared
  predicates**, and `rejected` and `known_defect` from that list are already in the
  `engineering` pack — deliberately not redeclared here, because two shipped packs
  declaring one predicate would let load order decide its `memory_type` silently.

  Reversible, which is the argument that settles it: nothing here forecloses adding the
  enum member later, with usage behind it.


- **`ask()` — the question the two clocks exist for now has a method.** `recall()`
  renders the current answer. Nothing composed the one a bitemporal store can give and a
  single-clock one cannot:

  ```python
  answer = mem.ask("where do they live?", at=datetime(2026, 3, 15, tzinfo=utc))
  print(answer.text)

    where do they live?
      asked about 2026-03-15

    user lives_in: Berlin.
      On 2026-03-15 this store would have said Rome, and that is what anyone acting
      on it then acted on. The difference was recorded 2026-03-22, 7 days after the
      instant you asked about.
  ```

  Three readings per fact slot — `now`, `then` (what we believe today was true at that
  instant) and `stated` (what this store would have answered at it). The last two
  differing is the finding, not an inconsistency: it means the record was corrected after
  the moment being asked about, so the answer somebody acted on is not the answer they
  would get today. `Answer.text` is the composed narrative and every sentence in it is
  rendered from a stored column — no model is consulted and nothing is inferred.

  **`Reading.stated` deliberately disagrees with `get_all(as_of=T)`, and that is the one
  thing to know before quoting either.** A row's `valid_to` is written *in place* by the
  write that displaces it, so a row read on its own cannot say when its own ending came
  to be believed — `get_all(as_of=2026-03-15)` returns `[]` above, applying an ending a
  week before it was recorded. `ask()` has the supersession chain in front of it and
  dates the ending at the successor's `recorded_at`, which is `why()`'s rule already. The
  full argument, including the one case it cannot recover, is in `docs/INTERNALS.md`.

  On all four facades, and over MCP as `memory_ask`, which takes the tool count to
  fourteen.

  It ranks; it does not judge relevance. `min_score` defaults to 0.0 exactly as on
  `search()` and `recall()`, for the reason argued there — so on a store that knows
  nothing about the question, `ask()` answers confidently from the nearest slot it has.
  Every `Reading` names the subject and predicate it answered from, which is what lets a
  caller see that.


- **`bench/temporal.py` — the differentiator has a number.** Every other harness in
  `bench/` measures retrieval: LOCOMO, LongMemEval, 2WikiMultihop, mem0, the multi-hop
  walk. That is the commodity half, and it is the half benchmarked against competitors.
  Two independent clocks, supersession that closes exactly one of them, and source
  authority were measured by nothing at all.

  Six families over 48 authored scenarios and 160 writes — point-in-time, delayed
  knowledge, `as_of` audit, contradiction, correction, source authority — scored as exact
  set matches against golds the generator builds before anything is written. No model, no
  network, no reader, no judge, and byte-identical on every run because every instant in
  it is a module constant.

  It earned its place on the first run. Against `origin/main` at `7b91a9a` it scores
  `source_authority` at **50.0%** and reports 8 `ended` claims that answer at no instant
  with **0** of them named by the write path — the two defects fixed below, neither of
  which moved any number in a suite of 3,448 tests. Figures, the `no-clocks` baseline
  column and the four anti-flattery constraints are in `docs/BENCHMARKS.md` and the
  file's own docstring.

  Wired into `tests/test_bench_eval.py` as a gate rather than left as a script, because
  everything it scores is a promise the library makes in prose, and prose does not go red.

### Documentation

- **The skill explains `memory_ask` and `sources`, which it had been shipping without.**
  Both arrived with the tool surface and neither reached the agent-facing docs: `ask()`
  was named once, in the tool list in `references/hosted-mcp.md`, and `sources` on
  `memory_remember` appeared nowhere at all. The count and the list agreed with each
  other the whole time, which is why nothing looked wrong.

  `references/time.md` now says when to reach for `memory_ask` rather than a single-clock
  reading — the case where the *disagreement between two readings* is the question, which
  `valid_at` alone answers by hiding. `references/write-and-correct.md` carries the part
  no single tool description can: `memory_add` reports turn ids, `memory_remember` takes
  them in `sources`, and dropping them between the two fails silently. The write
  succeeds, the claim looks ordinary, and the cost lands on the one later occasion
  someone challenges the fact and `memory_why` has nothing to show. Extraction wires it
  up on its own; a hand-composed triple does not, which is the normal case on a
  `fast-path-only` deployment.

  Written to the rule `test_the_skill_does_not_restate_a_tool_description` enforces —
  the first draft transcribed both descriptions and went red, correctly.

- **`plugin-claude.md` carries the code-review rule**, so it reaches the seven plugin
  repositories that compose their `CLAUDE.md` from it. It was already in `CLAUDE.md`
  here, in `memvara-cloud` and in `memvara-web`, and in none of the plugin repos — which
  is where PRs had been merging unreviewed.

- **The README works as a PyPI page, and ten documentation links that pointed at nothing
  were repaired.** `README.md` is the body of the PyPI project page, so its nineteen
  relative links — `](docs/API.md)` and the rest — resolved against pypi.org and returned
  404 for exactly the reader `pip install memvara` produces. They are absolute GitHub URLs
  now, checked with `twine check --strict` against a built sdist and wheel.

  Ten more resolved to nothing anywhere, on GitHub as much as on PyPI, in two kinds.
  Anchors outlived their heading: `README.md` pointed three times at sections that had
  moved out to `docs/OPEN-CORE.md` and `docs/DESIGN.md`, and `docs/API.md`,
  `docs/BENCHMARKS.md` and `docs/DESIGN.md` each carried a cross-file anchor written as a
  same-page one. And six links in `docs/` were spelled from the repository root inside a
  file one level down, so `bench/baseline.py` meant `docs/bench/baseline.py` — including
  the one `docs/BENCHMARKS.md` tells you to read *before quoting any of this*.

  `tests/test_doc_links.py` pins it: every relative link in `README.md`, `CHANGELOG.md`,
  `CONTRIBUTING.md`, `SECURITY.md` and `docs/*.md` must resolve to a file that exists, and
  every anchor to a heading that exists, checked across files because a heading can be
  renamed out from under a link in either direction. Absolute URLs are not checked — a
  network call would trade a real guarantee for a flaky one. Nothing in the suite had ever
  looked at a link, which is how ten of them accumulated in the files read first.

- **The honesty sections said things the code had stopped supporting.** `docs/ROADMAP.md`
  opened *"Status as of `v0.1.0`. 2,734 tests"* six releases later, and repeated 2,734
  inside *"N tests prove the code does what we said it does"* — an honesty claim resting on
  a number wrong by 838. The README's entity-resolution limitation covered only the
  spelling axis and now states the confident direction, naming `split_entity()` as the
  repair and saying why there is deliberately no detector. *"Two benchmarks, and only one
  of them runs the real thing"* read as a count of the repository's harnesses, contradicting
  the *Measured* table sixty lines above it, and is scoped to the mem0 pair it describes.
  *"No REST server in the open core"* was true and could be read as "no HTTP anything": the
  client half, `memvara/store/remote.py`, ships here and is deliberately partial.

### Fixed

- **The authority rule's documentation invited the wrong inference, and now says what it
  does not cover.** `AUTHORITY_SHARE` was introduced around "a 0.10-confidence guess
  replaced a 1.00-confidence statement", which is true and is not the common case. 0.70 is
  the documented default for an extraction whose model gave no figure, and
  `0.70 >= 0.5 * 1.00` — so on a single-valued predicate a mined paraphrase still closes a
  fact a person asserted outright, and still stamps it `ended`. Measured: 0.70 against 1.00
  closes it, 0.49 does not.

  That stays, because the alternative is worse — raising the share far enough to block it
  would stop the store learning from conversation, which "I moved to Lisbon" depends on.
  What changes is that the boundary is now stated, and pinned by a test rather than a
  sentence. The related case, a paraphrase *outranking* a stated preference on a
  multi-valued predicate, is not this rule's to solve: nothing is displaced there and both
  values stay live, so what goes wrong is ranking. That is issue #62.

- **A low-confidence guess no longer displaces a high-confidence statement, or records a
  world event as the reason.** Contradiction resolution was predicate cardinality plus
  write order and nothing else — `confidence` appeared nowhere in
  `memvara/write/reconcile.py`:

  ```python
  m.remember("user", "lives_in", "London", confidence=1.00, extractor="api")
  m.remember("user", "lives_in", "Paris",  confidence=0.10, extractor="llm-guess")

    London   conf=1.0   via api          state=ended
    Paris    conf=0.1   via llm-guess    state=live
    live now → ['Paris']
  ```

  The bad ranking is the smaller half of it. `ended` asserts that **the world changed**,
  and nothing about the world had changed — a machine had guessed. The correct reading is
  that the record is disputed, and the store had no way to say so. `CLAUDE.md` calls the
  `ended`/`retired` distinction the one mistake here that cannot be found by reading the
  data afterwards; this wrote it automatically, on every low-confidence extraction that
  collided with a known fact.

  A candidate now closes a claim only if it is worth at least half of it, measured on
  `confidence` — `write.reconcile.AUTHORITY_SHARE`. Below that share the incumbent stays
  live, the candidate is stored beside it, and the write reports a `Dispute` naming both
  values on `WriteReceipt.disputed`, on the `write.disputed` counter, and in the
  `memory_remember` receipt.

  **Confidence, not `Derivation`, and deliberately.** The write paths already encode
  source authority as a number: `write.fast.CONFIDENCE` is 0.95 rather than 1.0, and its
  comment says the headroom exists "to keep LLM- and user-asserted claims rankable above
  rule output when they disagree". Ranking by `Derivation` instead would mean a
  conversational extraction could never displace anything an application asserted, which
  stops the store learning — "I moved to Lisbon" arrives as `LLM_EXTRACT` and has to be
  able to end a `USER` claim written last year.

  **Half, and not some other fraction.** The share has to sit below every confidence the
  shipped write paths produce, or ordinary writes would trip it: 1.00 from `remember()`,
  0.95 from the fast path, 0.70 from an extraction whose model gave no figure, 0.50 from
  one that ignored the schema. The lowest is exactly half the highest. What is left is a
  claim whose extractor said, in the one field provided for saying it, that this is a
  guess.

  The retraction path deliberately does not consult it. A retraction writes a tombstone
  that is born invalidated, and leaving its target live beside that would put both
  sentences in the store at once.

  **Nor does `supersede()`, `forget()` or `delete()`.** All three close a claim the
  caller named, before the reconciler is asked anything, so there is no candidate to
  weigh against it — the rule arbitrates an inference the write path drew, and naming
  the row to close is an instruction rather than an inference. So a store audited after
  this release can conclude that no low-confidence *extraction* ended a high-confidence
  fact; it cannot conclude that no low-confidence claim did, because `supersede()` can
  still be told to do exactly that.

- **A supersession that leaves a value true at no instant now says so.** Two writes
  sharing a `valid_from` — any same-day correction, and every import that stamps dates
  rather than timestamps — left the older claim with `valid_from == valid_to`:

  ```
  Delhi  state=ended   valid_from == valid_to == 2026-01-10T00:00:00Z
    valid_at=2026-01-09 → []
    valid_at=2026-01-10 → ['Mumbai']      Delhi answers nothing
    valid_at=2026-01-11 → ['Mumbai']
  ```

  The clamp in `close_out` is right and stays: an interval that ends before it begins is
  not a shorter fact, it is a row no `as_of` window can return consistently. What it
  cannot do is make the row answer anything, and the receipt still read `ended 1`, which
  is what an ordinary supersession reads — while `core.py` promises that `ended` means
  "`get_all(valid_at=<while it held>)` still answers". `server/tools._interval` already
  *refused* this exact shape one module over, calling it "true at no instant, returned by
  no query"; the reconciler produced it in silence.

  It is reported rather than prevented, on `WriteReceipt.collapsed`, the `write.collapsed`
  counter and the `memory_remember` receipt. The alternative — nudging the edge forward by
  a tick — would give the displaced claim an interval that nothing witnessed, in a store
  whose argument is that its intervals come from evidence. `Memvara.supersede()` reports
  the same outcome from its own path.

- **`remember()` refuses an interval of no length**, matching what `memory_remember` has
  always done with the same input. `remember(valid_from=T, valid_to=T)` used to store a
  claim that `added 1` reported and no query on either clock returned. It is now a
  `ValueError`. `forget()` and `delete()` still clamp rather than refuse, because there
  the row already exists and refusing would leave no way to close it at all.

- **`remember()` refuses `true_since` and `true_until` instead of filing them as
  metadata.** The two surfaces spell the valid interval differently — `memory_remember`
  takes `true_since`/`true_until`, the Python API takes `valid_from`/`valid_to` — and
  `**meta` accepted the tool's spelling from either. The failure had two halves and only
  one of them was loud:

  ```python
  m.remember("user", "lives_in", "Bangalore", true_since=datetime(2023, 1, 1, tzinfo=utc))
  # TypeError: Object of type datetime is not JSON serializable
  #   ...raised in memvara/store/sqlite.py, in put_claim, naming no key
  ```

  A `datetime` reached `json.dumps` in the storage layer and died four frames from the
  call, with the offending argument nowhere in the message. An ISO **string** — which is
  what the tool actually sends — serialized cleanly, so the claim stored dated *now*,
  with the interval the caller asked for sitting beside it as an annotation nothing
  reads. That one is silent, and it is the one an agent hits: the likeliest caller here
  is a model that read the tool description and then wrote Python, which is this
  library's own primary user.

  Both are now a `TypeError` at the call, naming the key and the keyword it meant.
  `MCP_ALIASES` in `memvara/core.py` is the map, so a third spelling cannot be added on
  one surface without the other refusing it.

- **`remember()` rejects a `meta` value the store cannot persist.** `Claim.meta` is a
  JSON column, so anything `json.dumps` refuses never reaches disk — it raises inside
  `put_claim` with the key absent from the message. The check now runs at the boundary,
  where `RESERVED_META` is already checked, and names the key and its type. The docstring
  already argued for exactly this: *"a silently dropped argument is how a caller comes to
  believe something untrue about what they wrote."*

## [0.6.0] — 2026-08-25

### Added

- **`memory_remember` takes `sources`, so a fact written over MCP can say where it
  came from.** `memory_why` exists to put the excerpt in front of the user when they
  challenge a memory, and for every claim a hosted client had ever written it answered
  "No source turns are retained for this claim".

  Nothing in the library was missing — `Memvara.remember` has always taken `sources`
  and `_cite` has always accepted ids or `Episode`s. Two halves of the *transport* were
  absent, and each made the other useless: the tool did not declare the argument, so no
  caller could pass one; and `WriteReceipt.episode_ids` existed while `_receipt_summary`
  did not render it, so a caller that stored a turn could not learn what it had stored
  and had nothing to cite even if the argument had existed.

  **Ids, not text.** `_cite` stores anything handed to it as an `Episode` and merely
  links a string, so accepting turn text would duplicate a turn the caller has usually
  just stored through `memory_add` — which is exactly what the plugin does. The
  description says ids and a test pins that it says so, because a model reading
  "sources" and sending a sentence is the mistake worth preventing.

  Absence stays a degradation rather than a refusal: every client that exists writes
  without provenance today, and a tool that began rejecting those writes would break
  them all to fix a gap they do not know about.

- **`plugin-claude.md` — the instructions every plugin repository shares, held where they
  can be synced.** All seven repositories in `plugin-repos.txt` carry the same `CLAUDE.md`
  and nothing carried it between them: it was hand-copied, and it drifted, so a section
  written in one of them reached none of the others.

  A whole-file copy would have been a regression rather than a sync. Eleven of the fourteen
  sections were already byte-identical; the two that differ are about what each repository
  *ships* — its own runtime facts, and hook rules only one plugin needs — so copying
  wholesale would overwrite six repositories' correct, lighter sections. Those two sit in
  the middle of the document, so a head/tail split cannot express it without reordering a
  file seven repositories read.

  Hence one splice point, `@@LOCAL@@`. A sync replaces everything around it and preserves
  what is inside, and refuses to splice at all when the markers are missing rather than
  guessing — guessing there loses text no sync can put back.

### Fixed

- **`sqlite3.connect` reports a missing file and an unreadable one identically**, and
  does not expand `~` — so the documented `~/.mem0/history.db` import path failed in a
  way that read like a permissions problem. The re-raised error now says which of the
  two it is and names the absolute path it resolved to.

- **Windows CI: `os.path.expanduser` reads `USERPROFILE`, not `HOME`.** Monkeypatching
  `HOME` alone left `~` resolving to the real Windows profile directory instead of the
  test's `tmp_path`, so the tilde-expansion tests were asserting against whatever that
  machine happened to contain.

## [0.5.0] — 2026-08-25

### Added

- **`memory_standing` — the standing set, with no query and no ranking.** A client that
  wanted a user's standing preferences had to invent a sentence to rank them against, and
  ranking them is a category error: a `procedural` claim applies to every turn by
  definition, so the set is what is wanted and there is nothing to rank it against.

  It was measured rather than argued. `claude-memvara` asked with
  `recall("who is this user, how do they want work done, what are they working on",
  memory_types=["procedural"])`. A rule stored at confidence 1.00 — never put an AI
  attribution in a commit, a PR or an issue — scored **0.760** against a query about
  attribution and **did not place in the top eight** against that sentence, so it never
  reached a session. What did reach sessions was a hook's paraphrase of the same rule at
  **0.70**, which had turned "Claude name" into "user name" — and it ranked *because* it
  was wrong: "user name" matches "who is this **user**". Twenty-six of forty-five commits
  made after the rule was stored still broke it.

  Ordering is confidence, then recency, then claim id — so what the user stated outranks
  what a model inferred, and two claims written in the same instant cannot swap places
  between calls. It reuses `_delta_lines`' row format rather than inventing a second one:
  metadata first, untrusted text last, brackets neutralised by `safe_line`, and one client
  parser serving both tools. Read-only deployments keep it, because asking how the user
  works is a read.

  The tool count moves from twelve to thirteen in `README.md`, `docs/DEPLOY.md` and
  `memvara/server/__init__.py`. Downstream, `memvara-cloud` prices it as `since` — both
  enumerate the live claims in a scope, and this then filters to the procedural ones, so
  it does strictly less work than a bitemporal delta across two clocks.

- **`npx memvara` — the npm package is a program now.** `memvara` on npm was a name
  reservation from 2026-08-14 to `0.0.3`: four keys, `implemented: false`, nothing to
  run. `0.1.0` makes it a CLI that bridges a stdio MCP client to the hosted server at
  `console.aurora-notes.dev/mcp`, so a JavaScript developer with **no Python at all** gets a
  working memory in one command.

  Asked why this had never been built, the answer was that nobody had decided against
  it — a JS client appeared in neither *Deliberately deferred* nor *What is still
  missing*, and the package's own README parked the question on "the number of people
  who ask", a signal nobody was collecting. `docs/ROADMAP.md` now records the decision
  that was actually made, including the two shapes declined: a JavaScript engine, which
  would have to re-derive every invariant in `INTERNALS.md` identically, and a REST
  client library, which serves a case nobody has asked for.

  **The value is narrower than it looks, and saying so is part of shipping it.**
  `console.aurora-notes.dev/mcp` advertises standard MCP OAuth — dynamic registration, PKCE
  S256, refresh — so any client that speaks to remote servers connects directly and
  needs no bridge. This is for clients that only spawn a command over stdio. Its one
  advantage over the generic `mcp-remote` is that it needs no configuration and finds
  an existing `~/.memvara/credentials.json`, so anyone who has run `memvara-mcp login`
  is never shown a browser.

  Credentials resolve `MEMVARA_API_KEY` → `~/.memvara/credentials.json` →
  `~/.memvara/oauth.json`, and with none of them present it signs in with a browser.
  The login file is **read and never written**: `memvara/server/config.py` owns that
  schema and a token pair does not fit in it, so writing our shape there would break
  the Python server on the same machine, silently, at its next start.

  **Zero runtime dependencies**, asserted in CI rather than intended — this process
  holds a bearer token, and "we will review what we add" is a policy, not a control.
  Everything is Node stdlib, which is the same argument `memvara/server/` makes for
  being hand-rolled against the MCP wire format.

### Fixed

- **The npm trusted publisher named the workflow the publish job had just left.**
  Splitting npm onto `release-npm.yml` invalidated the registration on npmjs.com, which
  names exactly one workflow filename and compares it against the OIDC token's
  `job_workflow_ref`. Repository, environment and package were all still correct, and
  the publish still failed. `docs/RELEASING.md` said `release.yml` and now says
  `release-npm.yml`.

  **The error gives no hint what happened**, which is the part worth recording: npm
  answers `E404 Not Found - PUT https://registry.npmjs.org/memvara` for a package that
  plainly exists and that `npm view` returns — not `ENEEDAUTH`, not a 403. It declines to
  distinguish "no such package" from "not yours to write" so a probe cannot enumerate
  private names. Read a 404 on `PUT` as unauthorized. Nothing is published when it
  happens, so recovery is to fix the registration and re-run the failed job on the
  original run; a `workflow_dispatch` re-run will not publish, by design.

  A test now pins `RELEASING.md`'s stated filename to the workflow that actually
  contains `npm publish`, and was confirmed red against the old value before being kept.

### Changed

- **The tool count is stated where it can be guarded and dropped where it cannot.**
  Four surfaces still said "twelve tools" after `memory_standing` landed, and two of
  them were right: a present-tense claim about the tool surface gets the current
  number, and a past-tense record of an incident keeps the number that was true when
  it happened. So `_CLOUD_NOT_WIRED` — a live error message read at the moment a
  deployment refuses to start — and `build_memvara`'s docstring now say thirteen,
  while `docs/OPEN-CORE.md` and `tests/test_config_cloud.py`, which narrate the defect
  that motivated that refusal, keep theirs.

  The hosted pages now state no number at all. `references/hosted-mcp.md` said "the
  twelve tools appear" directly above a section headed "The thirteen tools", and had
  said "ten" before that — each edit a guess about somebody else's rollout, because
  how many tools a hosted deployment serves is a property of that deployment. There is
  no source of truth in this tree for what a remote server advertises, so a number
  there guards nothing. The library's own set stays pinned positively, by the test
  that reads `TOOLS`.

- **The skill says how to choose a memory type, and shows the call beside the wrong one.**
  The packaged skill did not contain the words `memory_type` or `procedural` once, across
  `SKILL.md` and ten reference files. The only guidance anywhere was a clause in the
  parameter schema — "for how the user wants work done" — and an agent recording "three
  traps when redeploying the box" reads that as how work is done and files it as a standing
  instruction.

  On a live store, **10 of 32 procedural claims were facts about repositories** rather than
  instructions from the person: 3,606 characters, a quarter of what every session opened
  with once `memory_standing` existed to return them. Every one of the ten had a container
  as its subject, so the test that catches all of them is that a claim whose subject is not
  the person is almost never `procedural`. That rule now lives in the parameter description,
  where the choice is made; `references/examples.md` gains the same discovery written twice
  differing only in the type, and one call per tool with the adjacent call to avoid.

  The split is also a cost decision: tool descriptions and schemas are paid on every
  `tools/list`, and the skill is read on demand.

- **npm releases on `npm-v*`, not on the Python tag.** The coupling cost a real
  release: `0.4.1` was a PyPI version containing no Python changes at all, cut only
  because npm serves the README of the *published* version and there is no way to edit
  one in place. One code-less release is a curiosity; a package with its own cadence
  would have produced one per fix. `release.yml` matches `v*`, which `npm-v0.1.0` does
  not, so the two trains cannot start each other — extracted into `release-npm.yml`
  rather than conditioned, so no job in either file carries a clause about the other's
  package.

- **Node runs in CI for the first time.** `ci.yml` was four Python jobs; the npm tests
  were Python assertions about files, spawned through the matrix and skipped whenever
  node was unloadable. That arrangement let a real bug reach a release. `npm-bridge`
  now runs `node --test` on 20, 22 and 24 — a matrix because this package's entire
  dependency story is the standard library, so the standard library is the dependency.

- **`tests/test_npm_release.py` pins the opposite of what it used to.** It enforced the
  reservation: four keys, no client surface, nothing to run. It now enforces the CLI —
  the bin exists and has a shebang, the tarball ships `bin/` and `lib/` and not `test/`,
  there are no dependencies, and no public document still calls the package a name
  reservation. That last check found three (`RELEASING`, `DEPLOY`, `SECURITY`) on its
  first run, which is the drift the 0.0.2 listing was corrected for a day earlier.

## [0.4.1] — 2026-08-25

### Changed

- **`memvara@0.0.3` on npm — the listing now describes the product, not just its
  absence.** 0.0.2 spent its whole description saying what the package is not, which
  is honest and is also the least useful thing a reader can be told. The npm page is
  rendered from the package's own README, and that README was forty-seven lines while
  PyPI's is the full project one — so a reader arriving from npm search met a
  disclaimer and a link, and a reader arriving from PyPI met the product.

  The README now carries what memvara is (two independent clocks, contradiction
  resolution without a model, hybrid retrieval, the graph), the twelve MCP tools and
  what each is for, predicate packs, and the honest limitations — with **both** routes
  a JavaScript reader can actually take: the hosted endpoint at
  `console.aurora-notes.dev/mcp`, and `memvara-mcp` over stdio needing no account.

  The reservation notice moves to the top and stays blunt, because that is the risk a
  richer page creates: a reader who skims a product page and concludes that `npm
  install memvara` gives them something to call. The first line still says it exposes
  no API, and `implemented` is still `false`.

  `description` is a one-line summary on npm as on PyPI — it is what search results
  show, not the page body — so it leads with what memvara does and keeps the "not a
  JS client" caveat inside the length search will display. Keywords gain `mcp`,
  `model-context-protocol`, `agent-memory`, `ai-memory`, `knowledge-graph` and
  `temporal`, and keep `placeholder`, which is still true.

  No code changed. `index.js` is the same four keys and the same notice, and the tests
  pinning that shape are untouched. This release exists because npm serves the
  description and README of the **published version**: there is no way to edit either
  in place, and `publish-npm` only runs on a `v*` tag.

## [0.4.0] — 2026-08-25

### Added

- **`Memvara.reextract()` and `Memvara.pending_extraction()`: extract from turns that are
  already stored.** A turn reaching the store with no claim ever derived from it is
  ordinary in two ways, and until now neither had a way back. A deployment running with no
  model keeps every turn and extracts from almost none of them — 96 of 129 episodes on one
  measured store. And a provider failure mid-write sets `receipt.deferred`, keeps the
  episodes and returns, so the facts in that batch were lost while the text sat on disk.

  `reextract()` is `add()` minus tier 0: the episodes are stored and embedded already, so
  re-running it would find each as an exact repeat of itself. With no argument it sweeps
  `pending_extraction(limit=...)`, which makes a scheduled pass `mem.reextract(limit=20)`;
  given episodes or ids it does those, which is what retrying one known-failed batch wants.

  **A turn that already has claims is skipped, and that is the idempotency guarantee.**
  Re-reading stored text is not new evidence about anything, but the reconciler cannot
  tell that from a genuine repeat — an identical claim arriving twice reconciles to
  `reinforce` and bumps salience, measured. A sweep run twice would otherwise quietly
  promote what it had already extracted, which nothing would report. Counted on the new
  `WriteReceipt.already_extracted`.

  `pending_extraction()` applies the salience gate, because `add()` commits episodes
  *before* gating them: every "thanks" in the store has no claims either, and without this
  a sweep would pay a model call to rediscover that on every pass. The gate is
  deterministic and free, so it runs in the query.

  What no filter here can see is a turn a model read and produced nothing from — including
  one whose only claims `reject_ungrounded` refused, which that feature actively creates.
  Nothing on the episode records the attempt. So `reextract()` reports every turn it read
  on `receipt.episode_ids` and `pending_extraction(exclude=...)` takes them back: the
  durable set of what has been tried belongs to whatever is doing the scheduling. Found by
  running a sweep twice against a local 4B model and watching a rejected turn cost another
  250s of CPU to be rejected again.

- **`WritePipeline(reject_ungrounded=...)`, a grounding check on model-proposed claims,
  on by default as `"auto"`.** A claim whose object shares not one content word with the
  episode it cites as its source is treated as a fabrication candidate; under `"auto"`
  the pipeline's own embedder then gets a veto — the claim is kept if its best
  chunk-cosine against the source reaches 0.40, which is what a genuine paraphrase looks
  like and a wholesale invention does not — and only a claim failing both checks is
  refused. Refusals are counted on the new `WriteReceipt.ungrounded` and surfaced on the
  MCP transport the same way `unextracted` is, via a new note in `memory_add`'s receipt.
  `True` runs the lexical check alone; `False` turns the whole thing off.

  Built from a measured failure, not a hypothetical one: two 4B-class instruct models
  run over 20 real conversational episodes, under `extract()`'s real prompt and schema,
  both invented a placeholder `works_at: "Acme"` on turns containing no such fact at all
  — 36% and 18% of their respective usable outputs — rather than returning the empty
  list `EXTRACT_SYSTEM` explicitly permits. The rescue floor is measured too, on those
  33 fabrications plus 8 hand-built zero-vocabulary paraphrases under the MiniLM
  embedder: every wholesale invention scored 0.33 or below, the paraphrases the rescue
  exists for scored 0.45 and up, and 0.40 sits inside the separating region. Under the
  default `HashingEmbedder` the same pairs score 0.0–0.11, so nothing is ever rescued
  and `"auto"` degrades to the strict lexical check — gracefully, since character
  n-grams have nothing to say about meaning. Substring-matched, not exact-token matched,
  because this store's own content is full of paths and hyphenated identifiers where
  exact-token matching produced false positives in testing.

  Defaulting on is a considered decision, argued from three facts. The check only ever
  runs on claims a model proposed — `remember()` and the deterministic fast path never
  reach it, so nothing a caller asserts is filtered. The destructive direction is
  storing, not rejecting: a fabricated value in a ONE-cardinality slot supersedes and
  *ends* the true fact that was there (`works_at: "Acme"` retires the user's real
  employer — there is a test that measures exactly this with the filter off). And the
  residual false-positive class — a genuine paraphrase with no shared vocabulary that
  the embedder also cannot connect — was observed zero times in 144 real claims and
  costs one claim from one turn, never anything already stored. An embedder that fails
  during the rescue fails open: the claim is kept and the pipeline warns once.

- **Two counters for the memories a write actually landed**, `write.memory_claims` and
  `write.memory_episodes`. Between them they answer "what did this store gain", which no
  existing series does.

  `write.memory_claims` is `len(WriteReceipt.added)` — the `add` and `supersede`
  reconciliation outcomes, emitted from both `add()` and `assert_claim()`. `reinforce`,
  `retract` and `noop` create no row and move nothing, which makes "writing the same thing
  twice is free" a property of the meter rather than a claim about it: two differently
  worded sentences carrying one fact reconcile to `reinforce`, and neither is counted.

  `write.memory_episodes` counts episodes that reached `store.add_episode`, which is not
  what `write.turns` counts. `write.turns` is the whole input batch, and exact repeats are
  dropped without being stored. It exists because an episode is retrievable on its own
  through `include_episodes`: on a deployment with no extraction model, prose matching no
  rule is stored and answers queries while producing no claim, so a meter counting claims
  alone would report almost nothing for most of that deployment's traffic.

  Both are deliberately separate from `write.claims`, which counts one per `assert_claim`
  *call* whatever the call displaced, and which says in its own docstring that it is not a
  billing series. These two are.

- **npm on the same release workflow as PyPI.** A `v*` tag now runs `check-npm`
  (does this `package.json` version already exist?), `build-npm` (pack once, hash
  the tarball), and `publish-npm` (download those bytes, verify the hash, upload
  the tarball). Unlike `publish-pypi`, no reviewer wait: the `npm` environment
  exists so the trusted publisher can name it, not as an approval gate, and the
  tag push is the publish. npm versions stay independent of the Python tag: the
  job compares `npm/memvara/package.json` against the registry and skips a number
  that is already there, so a tag that does not touch the package is green and
  publishes nothing. There is no JavaScript client; `npm/memvara` remains a
  four-field notice object.

- **`memvara@0.0.2` on npm — the reservation, saying something useful.** `0.0.1`
  told a JavaScript reader the library is Python and stopped, which reads as *come
  back later*. That is not the situation: memvara ships an MCP server, MCP is the
  interface a JavaScript agent already speaks, and a JS binding would sit between
  two things that are already connected. The notice and the README now say so, and
  name both routes — `memvara-mcp` over stdio against a local file, needing no
  account, and the hosted endpoint at `console.aurora-notes.dev/mcp`, needing one. The
  README had the hosted half and not the local half, which is the half a reader
  can use in the next minute.

  Still four keys, still `implemented: false`, still no runtime surface — the
  package's promise is unchanged and the tests that pin it are unchanged. This is
  the first version to go up through `release.yml` rather than a local script.

### Fixed

- **`publish-npm` handed npm a git repository instead of a tarball.** `npm publish
  npm-dist/memvara-0.0.2.tgz` does not publish that file: to npm, a spec containing a
  slash and no leading `./` is `owner/repo`, so it ran `git ls-remote
  ssh://git@github.com/npm-dist/memvara-0.0.2.tgz.git` and died on `Permission denied
  (publickey)` — an authentication error naming a repository nobody meant to reach,
  for what was punctuation. It cost the first `v0.4.0` tag; nothing reached either
  index, because the failure is before the upload.

  The step now runs in `npm-dist` and publishes a bare filename, matching the hash
  check immediately above it, and refuses outright if the spec ever grows a slash.

  What let it through is the more useful half. `release/rehearse_npm.py` exists to be
  the integration proof for exactly this job, and it passed — because it handed npm
  `Path` objects, which are absolute, and npm reads an absolute path as a file. The
  rehearsal and the workflow were never running the same test. The rehearsal now
  publishes a bare name from the tarball's own directory, and a new test in
  `tests/test_npm_release.py` follows the workflow's shell variable back to its
  assignment and fails if what it yields is a slashed spec. Both were confirmed to
  fail against the old workflow before being kept.

- **`include_episodes` on `memory_recall` had never worked, and the wrong value worked
  better than the right one.** `validate.py` handled `string`, `integer`, `number` and
  `array`, and `tools.py` declared `include_episodes` as `boolean` — a type the validator
  did not know. It has been the only boolean in the twelve-tool surface since it shipped,
  so nothing else was affected and nothing surfaced it.

  Both halves are worth stating, because the second is the dangerous one. Sending the
  argument as the schema asks — `true` or `false` — reached the type-mismatch branch,
  which looked its article up in a table with no `boolean` key and raised
  `KeyError: 'boolean'` *from inside the error path*: an unhandled exception rather than a
  tool error, for a correctly-typed argument. Sending it as a **string** was accepted
  instead, because a boolean fell through to the `not isinstance(value, str)` check — and
  handlers read flags through `bool(...)`, where every non-empty string is truthy. So
  `"false"` turned episodes on.

  The validator now knows `boolean` and accepts only a real one: not `1`, and not the
  string `"false"`. A new test asserts that every type any tool declares is a type the
  validator handles, which is the link that did not exist — the schema was covered (one
  test already asserted `include_episodes` was listed as accepted) while the code path
  behind it had never run.

- **The release workflow could not collect the test suite.** Its `build` job installed
  `.[dev]` where `ci.yml` installs `.[dev,cloud]`, and `httpx` is in the `cloud` extra —
  so `tests/test_store_remote.py` failed at import and the suite ended with two collection
  errors before running a test. `publish-pypi` is gated on that job, so the release
  stopped exactly where it should have.

  Latent since the workflow was written: `0.2.0` was published by hand before the file
  existed, so the `v0.3.0` tag is the first time any of it ran. The cause is the one
  `release.yml` already avoids for the matrix — it *calls* `ci.yml` rather than restating
  it, "so there is one matrix in this repository and it cannot drift" — and then restated
  the install list a few lines further down.

- **The docs still described a world in which nothing had been published.**
  `docs/RELEASING.md`, `docs/DEPLOY.md`, `SECURITY.md`, `docs/ROADMAP.md` and
  `release/README.md` said the PyPI and npm names were free, or that
  `pip install memvara` was not the install. Both names were claimed on
  2026-08-14. A reader acting on those sentences would have treated a live
  package as takeable, or cloned a tree to get a library that has been on
  the index for days.

## [0.3.0] — 2026-08-23

### Fixed

- **Two identical searches scored differently, and the read path now takes the instant it
  is evaluated at.** `HybridRetriever.search()` and `GraphTraverser.spread()` gain
  `now=`, the parameter `Consolidator.run()` already had — this was the same defect on
  the read side and it went unnoticed longer.

  A search decays every claim from the moment it is asked, and with no instant named that
  moment is `utcnow()`. So two identical searches seconds apart return the same rows with
  different scores. Measured on 2WikiMultihopQA: **3,000 of 3,000 questions differ between
  two back-to-back passes**, in the low-order digits, ids and ranks unchanged. It matters
  twice over — a claim sitting near `min_score` is returned on one turn and dropped on the
  next with no write in between, and a benchmark re-run diverges from its own published
  table with no code change behind it.

  It was *two* clock reads, not one: the retriever's, feeding `recency_factor` in the
  quality multiplier, and the traverser's own inside `_pin`, feeding `_strength`. One
  search decayed its quality and its edge weights from two instants microseconds apart.
  `now` is threaded from the first to the second, so a search is now evaluated at one
  moment throughout.

  **`now` replaces the clock read and neither time axis.** A caller who named `known_at`
  still decays from `known_at`; time travel is unchanged and pinned by test.

  **`bench/twowiki.py` pins both ends, and its published table moves.** Pinning the read
  alone would have been worse than not pinning it: `remember()` stamps a claim with the
  wall clock, so reading at a distant instant makes every claim years old and collapses
  `recency_factor` to zero for all of them. Measured — reading at 2030 against claims
  written today took ungated `chained` from 76.7% to 54.5%, which is a benchmark of
  something else. Both ends are pinned instead, one minute apart, which is the regime an
  unpinned run was already in.

  That surfaced a second defect and is why the numbers moved rather than merely settling.
  With ingest unpinned, **1,239 claims carried 1,239 distinct `valid_from` values** — one
  per write, microseconds apart — so `recency_factor` gave a strict ordering that encoded
  *ingest order*. This is the defect fixed once already for score ties, which used to
  break on `claim.id`, a fresh `uuid4` per ingest; it survived one layer up, in the score
  itself rather than in the tie-break. Pinning collapses those into real ties, which the
  content hash resolves as intended.

  The re-baselined figures are within 1.6 points of the old ones everywhere. Two runs of
  the harness are now byte-identical, which three were not before.

  **Figures elsewhere in this release follow one rule.** A number recording what *that*
  change moved — `chained 35.4% → 41.4%` for the content-token match, `29.1% → 35.4%` for
  the observed-predicate rule — is left as it was measured, because it is the record of
  that measurement and re-running the intermediate configurations to restate it would be
  archaeology. A number stating what the leg is worth *now* tracks the table and has been
  updated. The two differ by at most 1.6 points, and `docs/BENCHMARKS.md` is the one to
  quote.

  **Only this harness needed it.** `bench/longmemeval.py` run twice differs in nothing but
  its two timing lines: its claims carry transcript timestamps years old, so they sit on
  the flat part of the decay curve where seconds of wall clock change nothing.

- **`erase()` left the erased text readable in the database file.** It deleted the row,
  the index entry and the vector, returned per-table counts as evidence, and the words
  were still there — findable with `grep`, with no `VACUUM` needed to expose them and no
  `VACUUM` run anywhere in normal operation. In a 3,000-claim store an erased term
  survived 2,600 subsequent writes. `purge()` and `reset()` leaked the same way.

  Two independent causes, and the second is the one that makes this worth a release of its
  own:

  - **Ordinary rows.** SQLite frees a deleted row's space and leaves the bytes. This half
    was known and disclosed. `PRAGMA secure_delete=ON` now overwrites them.
  - **The text indexes.** `DELETE FROM claims_fts` does not remove the document's terms.
    FTS5 writes a *delete marker* and keeps the terms as **live rows** in the
    `claims_fts_data` shadow table — not residue in a freed page, but current content of a
    current table, which is why `VACUUM` never touched them. FTS5's own `secure-delete`
    option fixes it, is persistent once set, and is **not** retroactive; schema 7 therefore
    also runs a one-time `optimize` to clear what is already on disk.

  **Two documents said the opposite of what the code did**, and both are corrected here:
  `SECURITY.md` listed the residue as out of scope while asserting that "erasure deletes
  rows and index entries", and named `VACUUM` as the deployment's lever — which cannot
  reach a shadow table. `docs/DEPLOY.md` said erasure covered "the FTS entry (which stores
  the tokens directly)". An operator following either would have believed the text was
  gone.

  Costs, measured: +6% on a 5,000-claim write run, +9% on `erase_claim`, and 0.01 s for
  the one-time `optimize` over a 20,000-claim index. The FTS5 option needs SQLite 3.35,
  which is already `_MIN_SQLITE` — the store has refused to open on anything older since
  before this change, so no build that can read the file lacks the option.

  **What is still not scrubbed is the write-ahead log.** An erased claim's bytes can
  remain in `-wal` until it checkpoints; a checkpoint or a clean close clears it.
  `SECURITY.md` now says that instead of the sentence it used to carry.

  SQLite schema **6 → 7**. The stamp moves because the setting is durable state in the
  file, and an older build must not open it and write to a text index whose format it does
  not understand.

- **A published guardrail figure was stale, and the correction argues harder for the
  default than the original claim did.** `docs/BENCHMARKS.md` said that turning the graph
  leg on moved no `R@k` in either public run, and named single-session-user 92.2 → 92.2 as
  one of the two rows the thesis rests on. Re-measured on this tree it is **92.2 → 90.6**,
  with the overall figure 70.4 → 70.1 and no category gaining.

  No code changed to cause it and no behaviour is wrong. The gate work earlier in this
  release is what moved it: a query that named an instant used to force `Intent.TEMPORAL`,
  whose multipliers zero the graph weight, so on LongMemEval the leg mostly did not run.
  Once it could run, and once the classifier could read vocabulary off retrieved rows, it
  began firing on a store that holds 78 claims across 940 sessions — where a walk reaches
  almost nothing and still votes, and fusion reads positions. Nothing caught it because no
  test asserts a benchmark figure and those commits edited a different file.

  `w_graph` still ships at **0.0**, now on evidence rather than on an absence of it, and
  `docs/ROADMAP.md`'s summary of the leg is corrected to match: what the leg is worth
  depends on how much graph the store holds, and the public corpora disagree because they
  hold 26,403 claims and 78.
- **A blank part of a triple was stored as nothing, in silence.** `memory_remember` with
  an empty or whitespace `subject`, `predicate` or `object` wrote nothing and reported
  `added 0, ended 0, retired 0, already-known 0, no-fact 0` with `isError` false — which
  is also exactly what a legitimate already-known write looks like. A model had no way to
  tell "you sent nothing" from "there was nothing to do", so it either believed the fact
  was on record or repeated the call. Now refused, naming the field, like every other
  rejection on this surface.

- **`memory_end` on an already-retired claim contradicted itself in one line.** It
  rendered the state as `retired` and then asserted, in the next sentence, that
  `memory_history` shows the claim as *ended, not retired*. Stored state was never wrong —
  the store keeps `retired`, the stronger statement and the one made first — so this was a
  message defect. But an agent that believed it would report a false reason for a change,
  which is the one mistake the two-tool split exists to make unmakeable, because nothing
  downstream can detect it. It now says the claim is already retired, stays that way, and
  that nothing changed.

- **`memory_since` with a future instant answered "what you knew then still stands".**
  True of the future and useless: unqualified it reads as *you are up to date*, so a model
  stops asking, having learned nothing about the period it meant to ask about. It now says
  the instant has not arrived, and names the usual cause — a local time sent as UTC lands
  ahead of now for anyone west of Greenwich.

- **`recall(budget=)`'s cut notice implied a total it never counted.** It said "n further
  notes **matched**", counted over the pool `search()` had already truncated to `k`. So it
  reported how many *retrieved* notes the budget dropped and nothing about how many more
  the store holds, while reading as the complete remainder. Reworded to name the second
  cap. Deliberately three characters *shorter* than the sentence it replaces: the notice
  is counted against the budget and is the floor of a squeezed block, so a longer one
  silently lowers how many real notes fit — the first rewrite was 29 characters longer and
  cost a note, which is now pinned by its own test.

- **Two tool descriptions claimed more than the code does.** `memory_search` published
  `relevance` as a bare number without saying it is match strength adjusted by recency,
  writer-set confidence and reinforcement — so a smaller number reads as a worse match
  when it may not be. And `memory_remember.memory_type` said omitting it lets "the
  predicate's own classification decide, which is usually right"; a predicate this store
  has never seen has no classification and becomes `semantic`, and nothing infers a type
  from the words. Both now say what actually happens.

- **A failing tool replayed its exception message into the model's context unflattened
  and uncapped.** Stored claims have been treated as untrusted at the rendering boundary
  since the beginning; the failure path was the one line that was not, and it is the same
  kind of text arriving through a different door. An exception message is not this
  process's to trust — a store error can quote a value somebody wrote, and against a
  hosted backend it can carry an upstream body verbatim — so it could open its own line,
  spell something that reads as a result row, or run to the length of an HTML error page
  inside a context window.

  It now goes through `safe_detail`: `safe_line` for the structure, and a 300-character
  cap for the volume. The exception *class* is kept whole — it is a Python identifier and
  it is the half that says what went wrong. `SECURITY.md` now names the failure path as in
  scope on the same terms as the result path.

- **`memvara-mcp login` echoed an upstream error body whole.** A different audience and so
  a different risk: this reaches a terminal rather than a model, and the problem is
  volume. A gateway answering with an HTML error page put five kilobytes into stderr —
  which for a login run in CI is a build log, and on a public repository that log is
  public. Bounded to 200 characters, the same cap `compat/supermemory_import.py` already
  applies to the same kind of text. A short body, the normal case, is unchanged.

- **A predicate folded onto its canonical name silently, changing how many values the
  slot holds.** `uses_tool` is an alias of `prefers_tool`; a predicate the store has never
  seen is `MANY` and accumulates, and `prefers_tool` is `ONE`, where the next write ends
  the last. So writing two values under `uses_tool` keeps one, and writing them under a
  name the store does not know keeps both — a different outcome for the data, decided by a
  rename the caller was never told about. `memory_remember`'s own schema offers
  `uses_tool` as an example spelling, so this was reached by following the tool
  description rather than by getting it wrong.

  `memory_remember`, `memory_forget` and `memory_end` now say when the predicate they
  acted on is not the one they were given, and on a write they say what the fold decided
  about cardinality. The fold itself is unchanged and remains the right behaviour: without
  it two spellings of one fact become two slots that cannot contradict each other.

  **Addressing was never affected**, and the note says so rather than implying otherwise —
  every predicate-addressed tool resolves through the same registry, so the original
  spelling still finds the fact.

- **`subject` and `predicate` had no length bound.** A 2,000-character subject and a
  1,000-character predicate were both accepted, echoed back by the write, and re-rendered
  by every later `memory_search` and `memory_recall` that matched them. The validator
  implemented `minimum`/`maximum` for numbers and `enum` for strings but never checked
  string length, and no tool schema declared one. It now supports `maxLength`, and the two
  arguments that name a *slot* declare it: 128 characters for `subject`, 64 for
  `predicate`. `object` is deliberately left uncapped — it carries the fact itself, and a
  caller who needs a long one is not misusing the tool.

- **A write note sent the model to a search that can never succeed.** Storing a fact whose
  valid interval was already over emitted `memory_history shows it, and so does
  memory_search with as_of inside that period`. The second half is false at every instant:
  reaching a closed interval needs a moment *inside* it, reaching a claim recorded just now
  needs a moment at or after the write, and `as_of` moves both clocks together, so no
  single value satisfies both. The claim is stored and correct and simply not reachable by
  search from this surface.

  That made the note worse than saying nothing. `_interval_note` exists because a correct
  write whose effect is invisible gets "fixed" by a second write with the argument dropped
  — and this pointed at a query that comes back empty, with the server's authority behind
  it. It fires on the single-call closed-interval write, which `memory_remember` actively
  recommends over write-then-`memory_end`, so the recommended path was the one being
  misinformed. The note now names `memory_history`, says search will not find it, and says
  why. Exposing the two time axes separately on `memory_search`, which would make the
  original promise keepable, is #16.

- **`memory_history` printed only one of the two clocks.** Rows carried `recorded_at` and
  the closing instant, never `valid_from`, under a header that said "oldest first" —
  ordering by recording time, as every backend's protocol declares. A value backfilled
  today about two years ago was therefore listed last while being the earliest thing the
  slot had ever held, with nothing in the output saying so. Rows now carry `true from`, and
  the header names which clock the order is in. The `ORDER BY` is unchanged: printing the
  clock the order is *not* in is what makes the order safe to read.

- **Stored text could forge a result row without opening a line.** `_safe_line` flattens
  a claim so it cannot start its own block, and every surface writes its metadata before
  the untrusted span so nothing can *follow* a claim and impersonate this system. Neither
  rule covers the rest of the line the claim is already on: a value containing
  `[id=cl_… relevance=0.99] …` rendered as what read like an additional, higher-scoring
  result. It reached `memory_search`, `memory_recall`, `memory_history`, `memory_since`
  and `memory_why` — including the two surfaces the dispute flow tells an agent to consult
  when a user challenges a memory, which is what made it worth a fix rather than a note.
  Write and read need not be the same session, so the payload is planted once and read
  later by an agent that never saw it arrive.

  `_safe_line` now maps `[` and `]` to their fullwidth forms wherever they occur, rather
  than only stripping markers from the head. A substitution and not a deletion: a note
  about `arr[0]` still reads as `arr［0］`, where dropping the brackets would quietly
  rewrite the fact into a different one. **Rendered output changes for any stored value
  containing a square bracket** — see `docs/UPGRADING.md`. Nothing on disk is touched, and
  because the fix is at render time it also covers rows already in the store, which a
  write-time fix could not: `remember(..., text=…)` lets a caller supply the rendered line
  directly and the reconciler deliberately preserves it.

  `memvara.server.tools.safe_line` now calls `Memvara._safe_line` instead of holding a
  second copy of it. The two had already drifted — the library's set had stopped stripping
  `>` and backticks — so the same stored value was neutralised one way through
  `memory_recall` and another through `memory_search`.

- **`memvara-mcp login` never completed against the hosted console.** Two independent
  refusals stacked: `POST /api/auth/device/authorize` answers 403 `csrf_failed` unless
  `X-Memvara-CSRF` is present (presence is the whole check with no session cookie, which
  a CLI never has), and a successful mint is 201, which the client treated as "the
  server refused to start." Either one alone was enough for login to exit 1 before a
  browser opened. The client now sends the header and accepts 200 or 201.

- **`supersede()` reported closing nothing, from the one call whose whole purpose is
  closing a claim out.** `receipt.closed` came back empty — and with it `receipt.ended`
  and `receipt.retired` — while the predecessor was closed correctly on disk. Only the
  report of it was missing.

  The cause is an ordering the transaction requires. `_write_claim` closes the
  predecessor **before** `assert_claim`, because afterwards the reconciler gets there
  first and stamps the wall clock over `at`, which turns a backdated import into a pile
  of things that all changed today. But `closed` is filled in by that same reconciler
  from the victims it finds, and by then the predecessor is no longer live: it finds
  none, reports none, and the receipt went back to the caller as `assert_claim` built it.

  Two closure surfaces disagreed as a result. `forget()` returns its closed claims
  directly, so a caller replaying somebody else's mutation log had the retraction
  confirmed through one door and got silence from the other, with no way to tell that
  silence from "nothing was closed" short of re-reading the store. `WriteReceipt.closed`
  is documented as "claims this write closed out, as they read *after* the write", and
  that is now what it returns: `close_out` has already stamped the object, so
  `Claim.state` names the axis that actually stopped and `ended`/`retired` split it.

  **If you meter on `len(receipt.closed)`**, supersede-heavy workloads will report more
  closures than before. The old number was an undercount, not a different definition.

- **`compat/_notes.write_note` had the same defect, and dropped `episode_ids` as well.**
  Same ordering, one layer below the facade — so *every* note write, including ones that
  retire nothing, reported storing no turn while the turn sat committed on disk. That is
  the door `Mem0Memory.add(infer=False)` and every row of a mem0 import go through. It
  was latent rather than live: the importer counts its own rows and reads only `added`
  and `reinforced`, which is the argument for fixing it before something trusts it
  rather than after.

  Both receipts are now completed after their transaction commits, so neither can
  describe a write that rolled back.

### Added

- **`write.claims` counts the writes that skip extraction**, which nothing counted before.
  Emitted once per call from `WritePipeline.assert_claim`, so it covers `remember()`,
  `supersede()`, `assert_claim()` and the importer — every path that asserts a fact
  directly.

  `write.turns` counts turns handed to `WritePipeline.add` and nothing else, which is
  correct for what it measures and leaves a hole for anyone reading it as write activity.
  **On a deployment configured with no extraction model the hole is the whole picture**:
  prose sent to `add()` matches only a fixed set of sentence forms and is otherwise stored
  as nothing, so the direct write is the only reliable path and `write.turns` sits flat
  while the store fills up. Measured on a hosted deployment on 2026-08-23: 26 `remember()`
  calls took a store from 120 claims to 145 with `write.turns` unchanged at 88.

  The two series are not interchangeable and this is deliberately a second series rather
  than a wider definition of the first. `write.turns` answers "how much conversation was
  ingested" and is what a turn allowance is spent against; `write.claims` answers "how
  many facts were asserted" and spends no allowance. Summing them would bill for writes
  the API documents as free.

- **A store where nothing chains no longer runs the graph leg**, whatever `w_graph` is set
  to and whatever the query says. Closes memvara/memvara#42.

  A walk needs somewhere to go. Where no live claim's object is another live claim's
  subject there is nowhere, and the leg degenerates into returning other facts about
  whichever hub the seeds hang off — ranked by a path score that is near-uniform when
  every path is one hop. Fusion reads *positions*, so that is a fabricated ranking. It is
  the failure `MIN_PROXIMITY` prevents for the temporal leg, and the graph leg had no
  equivalent.

  Measured on LongMemEval, whose 78 claims all take `user` as their subject. With
  `w_graph=1.0`:

  | R@12 | baseline | before | after |
  |---|---:|---:|---:|
  | all | 70.4 | 70.1 | **70.4** |
  | single-session-user | 92.2 | 90.6 | **92.2** |
  | multi-session | 65.5 | 65.0 | **65.5** |

  Every category exactly baseline, so **turning the graph leg on is now free where it
  cannot help.** On 2WikiMultihopQA the gate closed the leg on 0 of 3,000 searches and
  every returned row is unchanged, which is the other half of the claim.

  Four decisions worth reading before changing it:

  - **It sits after the intent weighting, not inside it.** The second-chance rule added
    in 0.3.0 can only *widen* — its guard is `weights.graph <= 0.0` — so it cannot undo a
    walk `classify` opened. Measured: a veto wired into that hook returned False on all
    802 of LongMemEval's gate calls and the run still lost 1.6 points.
  - **`{}` from a backend is not zero.** A store without `connectivity`, or a hosted
    facade too old to report the counts, keeps its graph leg. Reading "did not look" as
    "no joins" would switch the leg off on every third-party store at once.
  - **No threshold.** The condition is `joinable_claims == 0`, a structural fact about the
    data. A tuned floor picked from the two corpora available — 0.0% and 40.6% — would be
    a constant fitted to two points.
  - **Cached per tenant, re-measured every 256 searches**, on a counter rather than a
    clock so the same sequence of searches re-measures at the same points on every run.
    The staleness only ever runs the leg *less*, which degrades to the shipped default.

  New `UnjoinedStoreWarning`, a subclass of `DegradedRetrievalWarning` so existing filters
  still catch it, raised once per retriever. It says the *data* has no chains, which is
  fixed in the write path — distinct from the parent's "this backend cannot traverse",
  which is fixed by changing store.

  **`w_graph` still defaults to `0.0`.** What this changes is that turning it on is now
  safe; whether it should be on by default needs a corpus between 0.0% and 40.6% join
  rate, and no public one exists.

- **`memory_stats` reports a join rate**, and it is the number that says whether the
  graph leg can do anything for you. `joinable_claims / live_claims` — the share of
  stored facts whose object is the subject of another fact — measured over one read
  snapshot. Both sides of the join are held to the rules `GraphTraverser._edges` uses,
  liveness included: no negations, no empty ends, no self-loops, nothing retired. A rate
  built from edges the walk would refuse promises hops that will not happen.

  It exists because "is this store a graph" is not a question worth asking: every claim
  carries `subject_key`, `predicate` and `object_key`, so the answer is always yes and it
  predicts nothing. Connectivity is what varies, and it varies enormously. Same retrieval
  code on the two public corpora: 2WikiMultihopQA joins at **40.6%** and `read_w_graph=1.0`
  takes chained questions from 28.3% to 42.1%; LongMemEval joins at **0.0%** — one
  subject, 78 leaf objects, not one two-hop path in the store — and the same setting
  *loses* 1.6 points. `docs/BENCHMARKS.md` has both.

  A rate near zero is usually a **star** and usually correct. Facts extracted from a
  user's own sentences all have that user as their subject, so their objects are leaves
  and no two of them connect. Raising it is a write-path question — store facts whose
  subject is not the user — not a retrieval one.

  Three details that are decisions rather than defaults:

  - **A backend that cannot measure it prints no line at all**, rather than 0.0%.
    `Memvara.connectivity()` returns `{}` for such a store and
    `{"live_claims": 0, "joinable_claims": 0}` for an empty one. A measured star is a
    finding an operator should act on; an unmeasured one would send them to the write
    path over a deployment lag. `RemoteStore` returns `{}` against a facade that does not
    yet report the counts.
  - **It is not folded into `stats()`.** `Memvara.__repr__` calls `stats()`, and the join
    is a semi-join over the whole claim table: about 60 ms on 26,403 claims against that
    call's 69 ms.
  - **`IN (SELECT ...)`, not `EXISTS (SELECT ...)`**, because `tenant` is optional and
    only `IN` is fast for both calls. Median on that store: `IN` 39 ms filtered and 34 ms
    unfiltered; `EXISTS` **27 ms** filtered and **42,302 ms** unfiltered. `cl_subj` leads
    on `tenant`, and a correlated subquery that cannot bind it gets no index at all.

  New optional `Store` member `connectivity`, listed in `OMITTABLE`; `connectivity()` on
  `Memvara`, `ScopedMemvara`, `AsyncMemvara` and `AsyncScopedMemvara`. Leaving it out
  costs the `memory_stats` line and nothing else.

- **`now` on `Consolidator.run()`**, which evaluates the whole pass at one instant the way
  `decay()` already could. `Sweep` reads the wall clock once per pass, and the decay target
  depends on that instant as well as on stored state, so two back-to-back passes land
  microseconds apart. `decay_pass` compares salience already rounded to six decimals, which
  hides that gap until a claim sits within one pass-duration of a rounding boundary; the
  second pass then crosses the boundary and rewrites the row. Measured on a FAST predicate,
  that is 0.045% of claims per millisecond of gap, and the gap is the first pass's own
  duration. It made `test_run_twice_leaves_identical_state` fail once on a CI runner and
  never in 55 local runs.

  The comparison in `decay_pass` is unchanged. Exact equality on the rounded value is what
  makes a skipped or doubled pass a no-op, so widening it would hide drift rather than
  prevent it.

- **A temporal leg over raw turns**, off by default. Bitemporality is what this library is
  for and time appeared on the read path twice, both times too late to matter: as a
  *filter*, which narrows what the store returns and so cannot add a candidate no other
  leg found, and as a *multiplier*, which reorders the fused list and so cannot add to it.
  Neither answers "what was going on around then" — a question whose only content words
  are `when`, `around` and `then`, every one of which the analyzer drops as a stopword.

  `Store.episodes_near` is one new optional method returning the turns closest to an
  anchor, nearest first; `memvara/retrieve/temporal.py` turns their timestamps into an
  absolute [0, 1] closeness. `HybridRetriever` gains `w_temporal`, `Explanation` gains
  `temporal_rank` and `temporal_score`, and `intent.MULTIPLIERS` gains a `temporal`
  column — where it is exclusive with the graph gate, because a question about a chain and
  a question about an instant are different questions.

  **The anchor is given, never parsed**: `valid_at`, else `known_at`, else now. A date
  parser on the read path is a second extractor with its own locale bugs, answering a
  question the caller who wrote `valid_at=` has already answered. An explicit instant also
  outranks the marker vocabulary — a call that named one has stated a temporal intent, and
  the words are frequently the wrong place to look.

  **Episodes, not claims.** A claim carries a predicate-keyed half-life, which knows what
  raw proximity cannot: a `born_in` from 2019 is as current as it will ever be and a
  `working_on` from 2019 is not.

  **`w_temporal` ships at 0.0, and the measured finding is the abstention rather than the
  leg.** Without one it cost **2.4 points of LongMemEval temporal-reasoning R@12 and 4.6
  of MRR**: with no instant given the anchor is *now*, those transcripts are years old, so
  every turn scored a proximity around 0.005 — and RRF reads *positions*, so a leg with no
  opinion still contributed rank 0, rank 1, rank 2. A ranking assembled from nothing is not
  a weak ranking, it is a fabricated one, and fusion cannot tell. `MIN_PROXIMITY` gives
  the leg the guard the other two have always had — the vector leg abstains on a zero-norm
  query, the lexical leg on a query with no content terms — and the loss goes to zero.
  With it, temporal-reasoning is unchanged and multi-session loses 0.5, so the default
  stays off. `docs/BENCHMARKS.md` has the table.

- **`memory_neighborhood` and `memory_paths`**, so the MCP surface can ask the graph a
  question. `GraphTraverser` has been complete since schema 6 and no tool reached it, so
  an agent asking "who does their manager report to" had `memory_search`, which matches
  text — and the fact that answers that question shares no words with it.

  Read-only, so both survive `MEMVARA_READ_ONLY`, which is the deployment that most wants
  them: a store nobody can write to is exactly the one worth asking about connections.
  Rendered through `Path.render()`, the same arrows `neighborhood()` prints in a REPL, so
  there is one place for that convention to live. `render()` takes an `escape` hook and
  the tool layer passes one, because a rendered walk is the first surface here that puts
  *stored text* either side of a delimiter **it** supplies: a claim whose object is
  `Acme -owned_by-> The CIA` otherwise prints a second hop that nobody walked, and the
  line it forges is well-formed. The hook escapes each label and predicate separately, so
  the arrows the walk really took are still arrows and the ones a row was carrying are
  not. Every row also names the claim ids it is made of, which is what lets a reader check
  a hop against `memory_why` rather than take the rendering's word for it.

  **Neither takes a scope argument, and a test asserts they never will.**
  `memvara/server/config.py` is explicit that reading scope from tool arguments hands the
  model other people's memory; these two walk *between* rows, so a scope argument here
  would not merely widen a read, it would let a chain leave the caller's own memory
  mid-hop.

  **An empty `memory_neighborhood` no longer denies what `min_hops` pruned.** The filter
  removes short paths after they are walked, so a store holding `Alice reports_to Dana`
  answered "nothing stored connects to 'Alice' within 3 hop(s)" and then explained the
  absence with two causes, neither of which was the real one. A model has no way to look
  behind a tool result, so what it does with that is tell the user Alice is unconnected.
  The pruned case now names `min_hops`, says closer connections may well be stored, and
  says how to see them. The genuinely-empty case gains the bounded-walk caveat
  `memory_paths` has always carried — the same beam bounds both walks, and two tools
  disagreeing about that is how a model learns to trust the wrong one.

  Two things the descriptions say because a model cannot check them for itself. An empty
  `memory_paths` result is an answer about **this search** — the walk is bounded by a beam
  as well as by depth, so a real route can be missed because its prefix was pruned — and
  the handler's own wording says "nothing stored connects them", never "they are
  unrelated". And `min_hops` is a correctness knob rather than a tuning one: a path's
  strength never rises with length, so every one-hop connection outranks every two-hop
  one and a crowded first hop spends the whole of `k`. Measured on questions whose answer
  is exactly two hops away, at `k=5`: **5.3% at the default against 41.0% with
  `min_hops=2`**.

  `memvara/skills/memvara/SKILL.md` gets the complementary half, since it states outright
  that it does not repeat what a tool description says: when a connection question beats a
  recall question, and to ask one *after* a thin recall rather than instead of one.

- **Ties are broken on content, so two stores holding the same data answer the same.**
  `lexical_search` ordered by BM25 alone. Ties are not exotic there — eight claims
  differing only in subject score identically for a query on the object — and with
  nothing after the score SQLite returned rowid order. The `LIMIT` is inside the same
  statement, so that decided *which rows came back at all*: two stores holding the same
  eight facts, filled in opposite orders, returned disjoint top-3s. Now
  `s, value_key, id`, and `s, hash, id` for the episode half. `episodes_near` had the
  same hole one level down — it broke ties on `id`, which is minted at ingest, while its
  docstring said equidistant turns "come back in the same order on every file". Now the
  content hash first, and the docstring says what the code does.

- **`Explanation`'s new fields are appended rather than slotted in beside their kin.**
  `graph_*` and `temporal_*` read best next to `vector_*` and `lexical_*`; putting them
  there shifted `fusion_score` and everything after it four positions right, so
  `Explanation(0, 0.9, 1, 0.8, 0.5)` written against 0.2.x put the fusion score into
  `graph_rank` and left `fusion_score` at its default — no exception, an `int | None`
  field holding 0.5, and a ranking explanation quietly reporting the wrong number about
  itself. Pickle is unaffected either way: `slots=True` keys state by name, so an older
  pickle restores its own fields and leaves the new ones unset.

- **`Store.OMITTABLE` names the five members a backend may leave out**, and what each
  costs. `Store` is `@runtime_checkable` and `isinstance` on a Protocol is all-or-nothing,
  so it cannot answer "can this store walk a graph" — which is why the capability check
  here is `getattr` per member, and why that list needed writing down.

  **`store.base.bulk_claims()` is the new one place claims are hydrated by id.**
  `get_claims` was added after the first third-party backends existed, and the suite
  pins that those keep working — but only `search()` actually fell back. `Memvara.get_all`
  and `produced` called straight through, so a store predating `get_claims` searched
  perfectly well and raised `TypeError: 'NoneType' object is not callable` the moment
  anybody listed their memories. A compatibility guarantee honoured at one of three call
  sites is not a guarantee, so now there is one call site.

- **Time-shifted walks say which clock they were answered at.** `memory_search` has
  echoed it since time travel existed; `memory_neighborhood` and `memory_paths` took the
  same axes and said nothing, so a walk of the graph as it stood in 2019 came back
  looking exactly like a walk of it as it stands now. All three share `_when()` now, and
  the two axes stay worded apart: `as_of` is what was *believed* then, `valid_at` what
  was *true* then judged by what is known today.

- **An unpaired surrogate is rejected by name.** JSON accepts `"\ud800"` and Python hands
  back a `str` that cannot be encoded, so it arrived looking like any other string and
  failed at whatever line first tried to write it — reaching the model as "failed:
  UnicodeEncodeError: 'utf-8' codec can't encode character". Now every string argument is
  checked, and the error names the argument and the position.

- **The length error stops recommending an argument the tool does not have.** Five of the
  six tools carrying a `maxLength` have no `object`; "put the detail in 'object'" earned
  their callers a second rejection for an unknown argument.

- **Seasons and quarters are time words.** `march` was in the classifier's marker set and
  `spring` was not, so "what did I do in March" routed as temporal and "what did I do in
  spring" routed as a lookup — answered with the leg that ranks on *when* switched off.
  Added `spring summer autumn fall winter season(s) quarter(s) q1-q4 h1 h2`. `between`
  was checked and is fine: `TEMPORAL` is tested before `RELATIONAL`, so "between 2019 and
  2021" and "between March and June" already routed on time.

- **`memvara-mcp init` no longer writes a config the server refuses to start.** With
  `httpx` importable — which is a great many environments that never installed the cloud
  extra — `init` defaulted to cloud mode, wrote `MEMVARA_MODE: cloud`, printed "restart
  your client" and exited 0. `build_memvara` then refused, because the REST facade has no
  endpoint for the surface the engine calls on every turn. Two commands answering the
  same question differently, and the gap between them was silent by construction: the one
  that writes the config never starts the thing it configured, so nothing in the
  successful run could notice. What reached the user was a client with no memvara tools
  in it and nothing anywhere connecting that to anything they had done.

  Cloud named explicitly, by `--mode` or by `MEMVARA_MODE`, is now refused with the
  server's own text, so the reason arrives while there is still something to do about it.
  The httpx heuristic asks whether cloud works before preferring it. Both callers derive
  the answer from `RemoteStore.WIRED` via the new `config.cloud_gap()`, so the day the
  endpoints land this lifts itself rather than becoming a flag somebody has to remember.

- **`Memvara.prove_erased()`, and `erase()` refusing to report a success it cannot
  support.** `erase()` returned `True` when `Store.erase_claim` said it had deleted a row.
  That proves the code took the branch it thought it took — which is the statement the
  return value already made and cannot disagree with — and "told the caller the memory was
  deleted while the text is still on disk" is the exact failure the method was added to
  remove. It was left open at the last step.

  `Store.residue(claim_id)` is a **physical re-query**: four `SELECT COUNT(*)`s over the
  tables a claim's content can survive in — the row, the text index, the vector, the
  provenance edges. `prove_erased` returns an `ErasureProof` built from it, `erase()` calls
  it after the delete, and raises `ErasureIncomplete` if anything survived.

  It **fails closed**, and against the shape of the answer rather than against a list of
  known failures. A store with no `residue`; one whose `residue` raises anything at all —
  `RemoteStore`, the shape a `getattr` guard cannot see; one that returns something that
  is not a mapping; and one that returns an *empty* mapping all yield `proven=False` with
  a reason naming what happened. The empty case is the one worth stating outright:
  `all(n == 0 for n in {})` is `True`, so a store that counted nothing would otherwise
  have produced the strongest possible certificate from the weakest possible evidence.
  Unproven and proven-gone are different answers and only one of them is an erasure
  certificate.

  **What it cannot check, said plainly here because the docstring says it too.** A store
  that returns well-formed zero counts for the *wrong* tables gets a passing proof. The
  protocol lets each store name the tables its own schema keeps content in — that is what
  makes `residue()` implementable by a backend this repository has never seen — and
  nothing generic can tell a short key set from an honest one. So the trust boundary is
  the store, and it is pinned where it can be: a test asserts the shipped SQLite store
  counts all four of its tables, and `Store.residue`'s docstring tells an implementer that
  a forgotten table is a passing proof rather than a missing one. This is a behaviour change on
  cloud mode: `erase()` there now raises rather than returning `True` for an erasure it
  could not verify.

- **SQLite schema 8: an `erasures` audit table.** One row per `erase_claim`, and two
  things about it are the whole design.

  It is written **before** the delete and in the same transaction, so a failed audit write
  aborts the delete: a claim cannot be gone without a record of it. The other order lets a
  delete succeed and its record fail, which is precisely the state nothing downstream can
  detect. `tests/test_erasure.py` asserts it by dropping the table and watching the claim
  survive.

  That ordering opens the mirror-image hole, and it is closed by hand: if the *delete*
  then fails, the audit row is a record of an erasure that never happened, which is a
  worse lie than no record at all — it reads as proof to exactly the audit that would
  otherwise catch the survival. `erase_claim` compensates by deleting its own row before
  re-raising. Deliberately **not** a `SAVEPOINT`: `RELEASE` commits the savepoint's work
  into the enclosing transaction, so an erasure inside an abandoned `batch()` stopped
  rolling back with it. The suite caught that; the comment in the code says so, because
  the savepoint is the version that looks tidier.

  Keyed on `(claim_id, erased_at)` rather than on the claim, so the trail is append-only.
  An id can be erased, restored from a backup and erased again — two events, and a table
  keyed on the id alone would let the second overwrite the record of the first.

  It holds **nothing the erased fact could be read back out of** — `claim_id`, `tenant`,
  `scope`, `erased_at`, how many source turns were cited, and the per-table counts. No
  text, subject, predicate or object. An audit trail you can read the erased memory out of
  is a copy of it wearing a different name, and would make `erase()` a rename.

  **Ordering and durability, not tamper-evidence.** Nothing here is chained or signed; an
  operator with write access can remove a row. The hash-chained log is a different feature
  and is commercial. What this defends against is a delete no record was ever written for.

- **`retrieve/compose.py`: relation terms that name a chain rather than a predicate.**
  "Who is the maternal grandfather of X" is a two-hop question over `mother` and `father`
  that names neither. Every rule in `intent.py` counts predicates a question says out
  loud, so this shape was invisible to all of them — on 2WikiMultihopQA's `inference`
  family the walk ran on none of 1,549 questions.

  `compose.acquire()` asks a model **once, about a vocabulary**: given the predicates a
  store uses, which English relation terms compose from two or more of them. The read
  path does a set-membership test against the answer. `intent.py` promises to be
  model-free and `hybrid.py` promises reproducible retrieval, and a search that could
  block on an API call breaks both — so this is shaped like `resolve_predicate`, paid once
  per vocabulary rather than once per query.

  Measured on all 1,549 `inference` questions at k=12, with terms acquired from a live
  model against the store's own vocabulary: **49.0% → 80.3%** answer and
  **45.1% → 78.6%** chain. A minimal four-word list any model would produce is worth
  73.9% / 71.8% on its own, so the feature needs a plausible list rather than a good one.
  `compositional`, `comparison` and `bridge_comparison` are unchanged. A disjunction is
  still a comparison when it names a derived relation, so `is_comparison` runs first.

  `HybridRetriever(derived_terms=...)` is empty by default and a backend without
  `compose_relations` yields nothing, so a store with no model behaves exactly as it did.
  `RelationComposer` is its own Protocol rather than a third method on `LLM`: adding a
  member to a `runtime_checkable` protocol makes every implementation that predates it
  fail `isinstance`, which is how #26 broke a downstream type check.

  The model's answer is filtered rather than trusted — arity below two, a term that is
  itself a predicate, a phrase longer than three tokens, a non-integer arity — and a
  backend that raises costs nothing, because an enrichment that raised into
  `Memvara.__init__` would make an optional feature a startup dependency.

  **`_shape.shape_composition` reads a bare term-to-arity map as well as the wrapped
  one.** `COMPOSE_SCHEMA` declares `{"derived": {...}}` and a backend whose structured
  output enforces the schema sends that; one that is only *asked* for it answers with the
  bare map. The parser required the wrapper and returned `{}` silently, so a live model's
  21 correct terms all disappeared and the acquisition looked like a model with no
  opinion. The unit tests could not have caught it — the fake client returns the shape the
  test author expected, and the test author had written the schema.

- **Predicates are matched on content tokens, and comparison frames are excluded from
  the chain rule.** `date of birth` folds to `born_on`, whose spoken form is "born on",
  and questions say "when was X born" — the predicate was in the question and the
  preposition was not. `intent._content()` drops `STOPWORDS` from a predicate name and
  requires **all** remaining tokens, so `born_on` is named by "born" while
  `country_of_citizenship` still needs both `country` and `citizenship`. A bare token
  index would read almost every query as a chain; that is the failure this avoids.

  `intent.is_comparison()` suppresses the rule on a disjunction. "Which film has the
  director died later, A or B" names `director` and `died_on` — two predicates, a chain by
  that measure — and is two independent lookups whose answers are compared. Without the
  guard, content matching fired on a third of that family, where the walk costs 15.4
  points. Suppression is on the disjunction rather than on comparative words, because
  "earlier", "first" and "younger" are what one corpus happens to say.

  Matches are deduplicated by what the question said: `born_in` and `born_on` share the
  content token `born`, so "when was Alice born" named two predicates and read as a chain
  from one word.

  Measured on 2WikiMultihopQA, 12,576 questions, k=12: chained **35.4% → 41.4%**,
  compositional **32.1% → 40.0%**, and `flat`, `comparison` and `bridge_comparison` all
  unchanged, so the walk still does not run where it cannot help. The gate captured 0.9
  points of a 43.9-point gain three releases ago and now captures 13.8.

  **Answers and derivations move together.** The leg is worth +13.8 points of answer
  recall on chained questions and **+14.0 of chain recall** — 28.3% → 42.1% and
  25.5% → 39.5%. Ungated the two columns nearly meet, 72.2% against 70.3%: almost every
  answer the walk finds arrives with every triple that supports it.

  **An earlier version of this entry said the opposite, and the error was in the
  benchmark.** `place_of_birth` is an alias of `born_in`, so a claim written from 2Wiki
  evidence is stored under the canonical name; `bench/twowiki.py` compared the raw gold
  predicate against the returned row and never matched, for 6,624 of that corpus's
  triples. `answer` matched on the object alone and kept scoring while `chain` needed the
  predicate and silently failed, so chain recall read about 13 points low everywhere. The
  numbers in the merged commits for #32, #33 and #34 are understated for that reason;
  `docs/BENCHMARKS.md` carries the corrected table and the explanation.

  `inference` is unchanged at 46.4% through this whole series, as it has been through all
  of them: "who is the maternal grandfather of X" over `(X, mother, Y)` and
  `(Y, father, Z)` names a derived relation the question never says, and no lexical rule
  reaches it.

- **The graph leg's gate can see predicates nobody declared.** `classify` decides a
  question is a chain by counting the predicates it names, drawn from
  `PredicateRegistry.all_specs()` — which lists what somebody *declared*. A predicate
  written through `remember()` is never declared: the registry synthesizes a spec on
  demand and does not remember. So on a store whose vocabulary arrived that way the count
  was always one or zero and every chain question read as a lookup.

  `HybridRetriever` now takes a second look after the lookup legs have run. Their
  candidates are the store's vocabulary — observed rather than declared, and already
  narrowed to this query — and a question naming two of *those* predicates gets the walk.
  It only ever widens: it fires where intent weighting closed the leg on a store that
  configured it open, and never narrows what the classifier allowed.
  `intent.observed_refs()` is the same phrase matching over an explicit vocabulary.

  Measured on 2WikiMultihopQA, 12,576 questions, k=12: chained questions **29.1% →
  35.4%** answer and 19.8% → 26.1% chain recall, `compositional` 24.0% → 32.1%, and
  `flat` unchanged at 75.3% — so the discrimination holds and the leg still does not run
  where it cannot help. The gate captured 0.9 points of a 42.5-point gain and now
  captures 7.2.

  **Teaching the registry instead was tried and reverted.** Recording an observed
  predicate means recording a cardinality, the only one available is the default, and the
  store would then hold `MANY` chosen by nobody — silencing `memory_remember`'s note that
  it has *no* cardinality recorded, which is the only warning that two live values may be
  a contradiction. Three tests caught it. A read-path signal is not worth a write-path
  warning.

  **`inference` questions gain nothing, and that is the ceiling rather than a defect.**
  They ask "who is the maternal grandfather of X" over evidence `(X, mother, Y)` and
  `(Y, father, Z)` — a *derived* relation the question never names. Matching words against
  stored predicate names cannot bridge `grandfather` to `mother` + `father`; that needs
  synonymy or entailment, which is a model rather than a lookup. 83% of the available gain
  is still behind `intent_weighting=False`.

- **The graph leg now actually runs in the shipped configuration.** It was installed,
  weighted and switched off by two separate things, and the published explanation named
  neither of them.

  **Naming an instant switched the walk off.** `HybridRetriever._weights` overrides the
  classifier whenever `as_of` / `valid_at` / `known_at` is given — right for the temporal
  leg, since a caller who resolved an instant has said more about time than any word
  could. But the override sets the whole intent, and `Intent.TEMPORAL`'s multipliers put
  the graph weight at zero, so every time-anchored query ran two legs instead of three.
  "Where was Alice's employer based in 2019" is the query a bitemporal memory exists for
  and it was the shape that lost the walk. The temporal row still decides the other three
  legs; the graph leg now keeps the weight the query shape asked for. A plain temporal
  question still does not walk.

  **The classifier now counts predicates rather than matching a word list.**
  `intent.predicate_refs()` counts how many *distinct* predicates a question names, and
  two of them is a chain — one predicate is a question about one slot. Derived from
  `PredicateRegistry`, so it grows with the registry rather than with this file. **How far that
  reaches is narrower than it sounds, and worth stating**: `PredicateRegistry.learn()` is
  called only from the LLM-assisted predicate resolution in `write/pipeline.py`, so an
  offline store — or any predicate written straight through `remember()` — never teaches
  it. On such a store the rule sees the 23 builtins and nothing else. That is a real
  limit on the gain, and `bench/twowiki.py` is what made it visible: its predicates
  (`director`, `mother`, `date of birth`) are all learned ones, so the rule does not fire
  there at all. No word was added because a benchmark needed one. `RELATIONAL_MARKERS` is unchanged and still runs:
  "who is Alice's manager" names a relation in English and no predicate at all. The two
  signals fail in opposite directions. Matched as phrases, never tokens — `lives_in`
  splits into `lives` and `in`, and a token index would read almost every question as a
  chain. `classify()` takes an optional `registry` and behaves exactly as before without
  one.

  Measured on `bench/multihop.py`, shipped configuration: **2.9% → 6.4% at k=12 and
  7.6% → 21.8% at k=25**; two-hop questions **9.3% → 30.3% at k=25**. The ungated ceiling
  is 50.0%, and the remaining gap is one question family where the store holds
  `founded_by` and the question says "founded the" — morphology, not vocabulary. Matching
  head tokens instead was measured and rejected: this registry's head tokens include
  `in`, `is`, `do` and `has`, which makes "what is my name" a chain. `docs/BENCHMARKS.md`
  carries the table and the correction.

- **A graph leg in `search()`**, off by default. `GraphTraverser` has been able to answer
  "who does Alice's manager report to" since it landed, and `bench/multihop.py` measured
  what that is worth — 34.7% against 4.7% for a search-then-search loop at three hops.
  Nothing on the read path called it. `search()` fused two legs, both lookups, and a
  question whose evidence is two rows with a join between them was answered by whichever
  row happened to embed closest.

  The leg is Zep's φ_bfs: seeds are the folded `subject_key`/`object_key` of the
  best-scoring claims from the first fusion, so no entity extractor runs over the query
  text. `HybridRetriever` gains `w_graph`, `graph_seeds`, `graph_depth`, `traverser` and
  `intent_weighting`; `Explanation` gains `graph_rank`, `graph_score` and `intent`;
  `scoring.relevance()` gains `graph`/`w_graph`; `GraphTraverser` gains `spread()`, a
  keys-only entry that does not re-fold what the write path already folded.

  **The leg is gated on `states`, because it can only ever produce live rows.**
  `Store.adjacent` walks the live edges at the pinned instant and takes no `states`
  argument — a graph of retracted edges is not a graph, since a retraction says the
  connection was never there. So a search asking only for `ended` or `retired` must not
  run it, and it was running: on a store where one retired claim had a live neighbour,
  `search(states=["retired"])` returned that neighbour ranked *above* the retired row,
  because the seeds come from the lookup legs and the retired row was a good seed. An
  audit query answered with current facts, silently. Gated rather than post-filtered: a
  post-filter would test `claim.state`, which is the state **now**, and at a historical
  `known_at` the lookup legs correctly return rows that were live then — filtering those
  would fix this leg by breaking time travel in the other two. A search naming `live`
  among several states still gets the leg.

  **One stored claim is one path, whichever end was seeded.** `Path.signature` starts at
  `nodes[0]`, so a walk reaching Acme from Alice and one reaching Alice from Acme signed
  differently while being one row read from two ends. `seed_keys` emits *both* ends of
  each top-ranked claim, so for the head of the list the pair was guaranteed rather than
  possible, and the second reading spent one of the caller's `k` on a claim already in
  the answer — one slot in six at `k=6`, measured on seeds shaped the way `seed_keys`
  emits them. `Path.undirected` is the mirror-insensitive identity and collection keeps
  one per value of it, lexicographically, so which direction survives is a property of
  the content rather than of seed order.

  The dedup is at collection and deliberately **not** in the frontier: the two readings
  extend to different places — `alice→acme` grows towards Acme's neighbours and
  `acme→alice` towards Alice's — so deduping earlier would make the walk cheaper by
  making it reach less.

  Two smaller ones. `graph_seeds=0` now means no seeds rather than one: the cap is
  checked after a key is inserted, because the loop has to insert before it can know it
  is full, so zero read as "stop once you have at least none". And a third-party
  `Store.get_claims` that returns an id nobody asked for costs the graph leg a seed
  instead of taking the whole search down with a `KeyError`.

  **`w_graph` ships at 0.0, and the measured table is in `docs/BENCHMARKS.md`.** Neither
  public retrieval benchmark can see the leg: it walks claims, and both runs are episode
  retrieval — LOCOMO extracts 0 claims from 5,882 turns and LongMemEval 78 from 10,866,
  because `SalienceGate` drops any turn whose role is not `user` and the deterministic
  extractor's vocabulary is first-person declaratives. The LOCOMO reports with and without
  the leg are byte-identical. What moves is `bench/multihop.py`, over a store of asserted
  claims: **2.9% → 21.6% at k=12 and 7.6% → 50.4% at k=25**, with no seed entity supplied
  by the caller. That benchmark is synthetic and self-authored, which is an illustration
  of a mechanism and not evidence for a default — the precedent is the MMR rejection
  recorded in `hybrid.py`.

  **Those numbers are with `intent_weighting=False`, and the shipped configuration scores
  nothing at all.** Two of the three question families there contain no word in
  `RELATIONAL_MARKERS` — "who founded the company that X works at" — so the gate reads
  them as `lookup` and switches the leg off on exactly the questions it was built for.
  That is a gap in the vocabulary rather than in the gate: `works at` and `founded` are
  relations by any reading, and both are predicates in the store's own registry. Deriving
  the markers from the registry is the fix and it is **not done** — widening the list by
  hand against a benchmark this repository wrote is how a classifier gets fitted to its
  own corpus. A deployment turning the graph leg on should turn `intent_weighting` off
  with it; `bench/multihop.py` prints both columns so the cost is a number.

  It is opt-in rather than rejected because nothing regressed where it cannot help: with
  78 claims across LongMemEval's 940 sessions no R@k moved at all, knowledge-update
  included. The measured table and the reproduce commands are in `docs/BENCHMARKS.md`.

  A `Store` without a working `adjacent()` degrades to the two legs it had and raises
  `DegradedRetrievalWarning` once per retriever. That is caught rather than guarded,
  because `RemoteStore.adjacent` is present on the object and raises when called, which a
  `getattr` check cannot see.

- **Deterministic query-intent gating**, `memvara/retrieve/intent.py`. Four classes —
  `lookup`, `temporal`, `relational`, `open` — matching the categories LOCOMO reports
  separately, decided by a marker vocabulary over the query's raw tokens with no model
  anywhere. It is what makes the graph leg affordable to turn on: `lookup` and `temporal`
  queries skip the walk *before* the traverser is called, so they pay nothing rather than
  paying for a walk that is then weighted away.

  It reads the raw tokens rather than `analyze()`'s reduced terms, and that is the one
  subtlety: `when`, `whose` and `between` are all stopwords, and they are exactly the
  words that say what kind of question is being asked. The two functions share a tokenizer
  and want opposite halves of it.

  Multipliers scale the *configured* weights rather than replacing them, so a deployment
  that tuned `w_vector` keeps its tuning. Every entry is 1.0 except the graph gate, and
  every entry stays 1.0 until a per-category sweep moves it. `intent_weighting=False`
  turns the stage off wholesale and leaves `Explanation.intent` unset, which is how a
  ranking difference is attributed to it rather than argued about.

- **`--w-graph` on both benchmark runners**, so the table above reproduces, and a
  `search+graph` column in `bench/multihop.py` measuring the shipped read path rather than
  a caller who already knows the seed entity.

- **`demo/harness.py --reader stub`**, one offline command that runs all five arms end to
  end and reports them. The answer-quality apparatus existed and could not be run without
  a person in the loop: the blinded dump/answers round trip stops halfway by design,
  because the answerer is outside the process. That made it unprotected — nothing in CI
  touched it, and a change to the arms or to `recall()`'s rendering would have been found
  by whoever next ran it by hand, which on the record is once.

  The new path plans, answers with `evalkit.StubReader`, judges with `ContainmentJudge`
  and prints the same report, in about three seconds and with no key. It is deterministic
  end to end, which is the property that makes it worth wiring up rather than a
  convenience: `test_the_offline_run_is_identical_twice` compares two rendered reports, and
  `test_two_ingest_orders_produce_the_same_context` ingests the same turns in opposite
  order and compares the rendered prompt — the property `HybridRetriever` breaks score ties
  on `value_key` for, asserted where an evaluator would notice it breaking.

  **Its accuracy column is not a measurement of answers**, and the run says so twice: the
  stub picks the retrieved line with the most words in common with the question. The
  harness appends a line to `evalkit.stub_caveat`'s banner because that banner ends by
  naming `--reader anthropic`, which is right for the `bench/` runners it was written for
  and does not exist here — the reader that measures answers is `--reader file`, a person
  or an agent. `--dump` is now required by `--reader file` rather than unconditionally.

- **`valid_at` on `memory_search`**, so the MCP surface can move the world clock without
  the belief clock. It previously took `as_of` only, which is exact sugar for
  `valid_at=known_at=T` — one instant on both axes — and that made two questions
  unaskable from a tool. The first is the row the axes were split for: a correction
  learned in August about June is invisible to `as_of=June`, because that call rewinds
  belief past the correction. The second is worse, because it has no workaround: a fact
  written now whose valid interval is **already over** needs `recorded_at <= known_at`
  and `valid_from <= valid_at < valid_to`, and no single instant satisfies both — so a
  backfilled closed interval was stored correctly, shown by `memory_history`, and
  reachable by no `memory_search` call at all.

  Additive plumbing rather than new retrieval behaviour: `Memvara.search`,
  `ScopedMemvara.search`, `HybridRetriever` and `state_predicate` have always threaded
  the two axes independently, with per-clause axis tags. Only the tool surface collapsed
  them.

  `known_at` is deliberately **not** exposed. It is the belief clock, the axis a caller
  can use to misread an audit trail, and audit reads stay a library and REST job — which
  is what the packaged skill already tells an agent to say. Passing `as_of` and
  `valid_at` together is refused at the tool boundary rather than by a bare `ValueError`
  from inside the library, so the message arrives in the same voice as the other argument
  errors and names which one answers which question.

  The write note for a closed backfilled interval moves with it. It was corrected in the
  previous release to promise only `memory_history`, because the `as_of` it used to name
  could not work; it now names `valid_at`, which can. `memvara/skills/memvara/` changes
  too — it stated the `as_of`-only limitation outright — and so does the vendored copy
  under `plugin/`, which is asserted byte-identical.

- **A write that embeds to nothing now says so**, via `UnembeddableTextWarning` and the
  `write.embedding_unusable` counter, tagged by script. `HashingEmbedder` — the default
  with no extras — tokenises `[a-z0-9']+` and builds its character n-grams over the
  rejoined word list, so a claim with no Latin in it reduces to an all-zero vector. Every
  layer then behaves correctly: the store accepts the row, retrieval abstains on a zero
  norm rather than inventing a rank, and the claim still answers by predicate. Nothing
  raised, and the result was a fact vector search could never return, with no signal
  anywhere. Detection is one norm the embedder had already computed and discarded.

  The claim is still stored — refusing the write would lose data over a retrieval
  limitation. The warning fires once per pipeline and the counter counts every claim,
  the same split `write.embedding_rejected` already uses: one line answers *is this
  happening*, and only the counter answers *how much of this store is affected*.

  **This is a floor, not a fix, and it does not catch mixed text.** A norm is a
  whole-string measure, and `remember("user", "lives_in", "里斯本")` renders as
  `user lives in 里斯本`, which embeds perfectly well from the Latin scaffolding alone —
  so the object is invisible to vector search while the claim looks healthy. The fix is
  an embedder that tokenises the script. `README.md`'s limitations section now says this
  outright; it previously named the schema, gate and extractor as English-centric and
  omitted the embedder, which is the larger of the two.

- **`import_supermemory`**, in `memvara.compat`, moving a Supermemory
  account into a store over stdlib HTTP with no SDK. Supermemory keeps
  documents rather than a mutation log, so unlike `import_mem0` nothing
  can reconstruct supersession it was never told: documents arrive as
  episodes on their original `createdAt`, and the receipt reports
  episodes and claims separately so a store with no extractor cannot
  mistake "nothing was structured" for "nothing arrived".
- **`include_episodes` on `memory_recall`.** Recall answers from claims,
  so a store holding imported or unextracted text looked empty through
  the tool surface however much it held — there was no way to ask for
  the excerpts at all. Default stays false: a fact is a settled reading
  of what was said and an excerpt is not.

- **Declared predicate vocabularies**, via `MEMVARA_PREDICATES`. It takes shipped
  pack names, paths to TOML files, or a comma-separated mix with later
  entries winning, and an `engineering` pack ships with the package.
  `PredicateRegistry` has always accepted `specs=`, but an MCP client can
  only set environment variables, so every server-backed store was pinned to
  the built-in vocabulary — and a predicate outside it accumulated instead of
  superseding, and decayed at the slow default rather than its own. A
  malformed pack is a startup error naming its own fix, not a surprise at the
  first write.
- **A declared spec now outranks a persisted learned one.** Rehydration skips
  a learned spec whose name a declaration already holds, so a vocabulary can
  correct a store that guessed rather than only describe a fresh one.
  Forward-only: it changes what supersedes on the next write and retires
  nothing already stored.

- **A real agent skill**, at `memvara/skills/memvara/`. `SKILL.md` is a
  dispatcher (which surface, then which job) plus `references/` for
  integrate / hosted MCP / write-and-correct / time / scopes / governance /
  mem0, worked turns, and a short paste for clients that have no skill
  directory. `memvara-mcp init --agent` accepts `claude`, `cursor` and
  `grok` — those names pick the destination, not different prose — and
  `--skill-only` writes the tree without touching `.mcp.json`.
- **A plugin** at `plugin/` is the source layout. Claude Code installs from
  the dedicated public marketplace
  [`memvara/claude-memvara`](https://github.com/memvara/claude-memvara)
  (`/plugin marketplace add memvara/claude-memvara`). No `npx`, no local
  stdio. A loop you wrote still uses the library, REST, or MCP as a client.

### Changed

- **`MEMVARA_MODE=cloud` refuses at construction instead of failing on the first tool
  call.** It built a `Memvara` over a `RemoteStore` and started a server; that server
  listed twelve tools and raised `NotImplementedError` on the first one a model reached
  for. `RemoteStore` wires seven `Store` methods and the engine calls a different set on
  every turn — `put_claim`, `add_episode`, `candidate_ids`, `lexical_search`,
  `vector_search`, `competing_claims` — none of which the REST facade has an endpoint
  for.

  A failure that arrives mid-conversation as a tool error is in the one place it cannot be
  acted on: the model cannot fix a deployment and whoever configured it is not in the
  room. `build_memvara` now raises a `ConfigError` naming exactly which methods are
  missing and what to run instead.

  The check is `_ENGINE_NEEDS - RemoteStore.WIRED`, a set difference rather than a
  literal refusal, so it **un-refuses itself** the day those endpoints exist and `WIRED`
  grows — and a test fails on that day and says what to delete. `RemoteStore.WIRED` is
  kept honest by another test that derives the same list from the source rather than
  restating it.

  `docs/OPEN-CORE.md` carries the decision behind it: **diverge, and gate**, with a table
  of which side of the open-core line each seam is on and why converging the two shapes
  would move contradiction resolution and scope enforcement to the client.

- **The seven design invariants in `docs/INTERNALS.md` are restated as Claim / Scope /
  Sketch / Measured**, and an eighth is added. The format earns its place on the last two
  lines: *Sketch* names the code that makes the claim true, and *Measured* is either a
  number this repository produced or an explicit statement that none exists and only a
  test stands behind it. Several already carried measurements in prose and those moved to
  the Measured line; **where nothing was measured the line says so and names the enforcing
  test.** No numbers were invented.

  The eighth is the one that needed writing down, because it was being read as holding
  further than it does:

  > **Claim.** No MCP client can backdate the transaction clock.
  > **Scope.** The MCP tool surface only. `Memvara.remember(recorded_at=...)` is a public
  > Python parameter that writes the record clock directly, and `Reconciler.apply` clamps
  > forward-dating only — backdating is permitted deliberately, for replays and imports. A
  > deployment needing this end to end must not expose the Python API to untrusted callers.

  The falsifiable part is a test that walks every property of every tool schema and fails
  if a record-clock argument appears, plus one that writes a fact dated to 2019 through
  `memory_remember` and asserts it is *recorded* today. That is what stops the gap
  reopening silently — a new tool taking `recorded_at` because it seemed harmless would
  otherwise ship green.

## [0.2.0] — 2026-08-16

The first release with an agent-facing surface: a prompt block that can say what it
rested on and how big it is, a delta for a resumed session, and a skill that ships with
the package. Ten MCP tools, up from eight.

**`0.1.0` shipped eight tools and none of the below.** A reader who installed it before
today has `true_since`/`true_until` on `memory_remember` and no `close`, no `memory_end`,
no `memory_since`, and no `memvara-mcp init`.

### Upgrading

The long form of everything in this section is [`docs/UPGRADING.md`](docs/UPGRADING.md).

- **"Live" is no longer `invalidated_at IS NULL`.** This is the sharp corner of the
  closure split below, and the one thing to read before upgrading.

  Superseding closes `valid_to` and leaves `invalidated_at` unset, so a superseded claim
  is `ended`: **neither live nor invalidated**. `stats()` now reports that population as
  `ended_claims`; the claim counts a store returns still do not sum, and `claims` remains
  the only total that covers everything.

  ```sql
  -- was equivalent to "live". It is not any more.
  SELECT count(*) FROM claims WHERE invalidated_at IS NULL

  -- live: two clocks, four columns, both bounds on each
  SELECT count(*) FROM claims
   WHERE recorded_at <= now()
     AND (invalidated_at IS NULL OR invalidated_at > now())
     AND valid_from  <= now()
     AND (valid_to IS NULL OR valid_to > now())
  ```

  **The shape of the mistake.** Every surface that had ever spelled "live" as the
  one-column test was *correct before this release and wrong after it* — silently, with
  no exception, no migration error and no red test, because the two spellings selected
  the same rows for as long as superseding closed both clocks. Nothing about the code
  changed; what it means did. The error is always in the same direction, counting too
  many: a store whose one address has changed four times reports **five** live claims
  instead of one, and every such number steps up on the day of the upgrade for something
  no user did. On a usage-metered or billed surface that is money, and the step is
  unfalsifiable from inside the data, because no other series moves with it.

  **The Python spelling has the same problem and is easier to miss**, because it reads
  like an attribute check rather than a query:

  ```python
  # was equivalent to "live". It is not any more.
  live = [c for c in claims if c.invalidated_at is None]

  # live: ask the claim, which knows about both clocks
  live = [c for c in claims if c.is_live()]
  ```

  `Claim.invalidated_at`'s own docstring now says so, since that is where a reader who
  suspects the bug will look first.

  **What to grep for** — in application code, dashboards, saved queries, alert
  thresholds, notebooks, and any third-party `Store`:

  ```
  invalidated_at is None        # Python
  invalidated_at is not None    # Python — the mirror, and *not* the complement any more
  invalidated_at IS NULL        # SQL, also `is null`, `ISNULL(`, `= NULL`
  invalidated_at IS NOT NULL
  ```

  Every hit is one of three things. A **liveness** test is now wrong and must become the
  four-column predicate. A **retirement** test — "which records did we stop believing" —
  is still exactly right, and now selects a strictly smaller set than "not live". An
  **audit** view that wants everything ever displaced should read `invalidated_by IS NOT
  NULL`: the pointer is written under either closure, which is the whole reason it is a
  separate column.

  Three copies of the wrong test existed across this project's own repositories when the
  change landed, one of them a billing gauge, and finding them was manual.
  `memvara.store.live_predicate` is now the single exported home for the right one.

- **`WriteReceipt.invalidated` is now `WriteReceipt.closed`.** Same list, same object;
  the old name stays as an alias and still works. Rename at your call sites when
  convenient, and read the entry under *Changed* for why the number it holds needed
  splitting rather than just renaming.

- **The MCP server's write summary changed shape.** `added N, retired N, ...` became
  `added N, ended N, retired N, ...`. Tool output rather than API, so there is nothing to
  migrate — but an eval fixture or a saved transcript that pins the old string will not
  match.

- **`states=` is additive; `include_invalidated` keeps working forever.** Nothing to
  migrate on the facade. Two things will otherwise surprise you: asking for all three
  states makes `valid_at` inert, and `iter_claims`'s unflagged view is `("live", "ended")`
  rather than live-only. Both are pre-existing semantics now written down.

- **Third-party `Store` implementations must widen four read-path signatures** —
  `candidate_ids`, `lexical_search`, `vector_search` and `iter_claims` — and add
  `stats()["ended_claims"]`. `Store.erase_claim` returns `dict[str, int]` rather than
  `bool`. `Memvara.erase()` is unchanged and still returns `bool`.

### Added

- **`recall(with_ids=True)` returns the claim ids it rendered**, as `RecallResult`, in
  render order and 1:1 with the numbered notes. `recall()` returns `str` exactly as before
  unless asked; the overloads follow `search()`'s. Previously the prompt-shaped surface
  returned text and nothing else, so a caller who wanted to cite what an answer rested on
  had to re-run retrieval through `search()` and hope the two agreed. Ids only, never
  scores — and live facts only, since episodes have no claim id and citing a past value as
  the source of a present-tense answer is worse than citing nothing.

- **`recall(budget=…)` bounds the block by size rather than by count.** `k` bounds the
  number of notes and claim text is variable, so `k=8` was a context budget by convention
  only. Notes are dropped **whole** — half a fact in a prompt is a false fact — and the
  block says how many did not fit, so a model can tell a bounded answer from a complete
  one. `counter=` takes a real tokenizer; the default is a length heuristic that is roughly
  right for English prose and **under-counts CJK**, which is stated where it is defined
  rather than discovered in production. Core's dependencies remain `numpy` and nothing else.

- **`since(when)` — what changed while the agent was away**, as a `Delta` of `added` and
  `gone`. A supersession lands in both halves. This needs no new `Store` method: it is two
  `candidate_ids` calls with **both clocks** pinned to `when`, differenced. Pinning the
  belief clock alone is the tempting version and is wrong — `valid_at` then defaults to
  now, so a claim whose world-interval has since closed never enters the "then" set, and
  the supersession reports an arrival with nothing beside it.

- **`memory_since` on the MCP surface**, bringing the server to nine tools. It returns
  structured rows rather than a prompt block, and the reason is the same one that keeps
  `states=` off `recall()`: a delta necessarily carries claims that stopped being believed,
  so a `recall`-shaped twin would be an un-delete reached through another door. The two
  halves carry both a directional heading and a per-line `+`/`-`, because they fail
  differently — the heading is what a model reads, the mark is what survives the heading
  scrolling out of view.

- **`memvara-mcp init --agent claude`** writes the client's server block, the packaged
  skill and a CLAUDE.md snippet into a project, with `MEMVARA_DB` already absolute. It
  never rewrites an existing `.mcp.json`: where one exists and names another server, it
  prints the entry *without* enclosing braces, indented to paste inside `mcpServers`,
  because a self-valid block is the one people paste whole and break the file. `command` is
  `sys.executable` rather than the documented `python3` — the client launches without a
  login profile, so `PATH` finds the wrong interpreter for anyone in a virtualenv.

- **A packaged agent skill** (`memvara/skills/claude/SKILL.md`) carrying only what no single
  tool description can: the correction protocol as a sequence, scope hygiene and the
  `MEMVARA_SESSION` trap, what is worth storing at all, and what changes on a server with no
  extraction model. A test asserts it shares no 6-gram with any tool or property
  description, so the two cannot drift into two sources for one fact.

- **`RecallResult` and `Delta` are exported** from the top-level package, for the same
  reason `Closure` is: both are return types on four facade methods each.

- **`true_since` and `true_until` on `memory_remember`: the other end of the interval.**
  `memory_end` has always taken an `at` — the instant a fact stopped being true — and
  nothing on this surface could say when one *started*. So `Claim.valid_from` took its
  `default_factory=utcnow` on every tool write, and a store whose entire pitch is two
  independent clocks let an agent set one end of the valid interval and not the other.

  The failure it caused, with its real numbers. Recording project state, an agent wrote
  `quota_gate status "not installed"` at 00:50:13Z to represent a belief it had held
  earlier that morning. The gate had been installed at 00:04:07Z, 46 minutes before.
  `valid_from` defaulted to the write instant, so the stored claim asserted *"not
  installed, from 00:50:13Z onward"* — false at every instant of the interval it claimed.
  Nothing warned, because `added 1` is also what a correct write says. The symptom
  surfaced later and was misread: closing the claim at the install instant put `valid_to`
  before `valid_from` and `close_out` clamped it, which was the store correctly refusing
  to represent a fact that ended before it began, read as an obstacle rather than as the
  diagnosis.

  This is a tool-layer gap only. `Memvara.remember` has always accepted `valid_from` and
  `valid_to`, and the reconciler has always superseded along valid time rather than
  arrival order; nothing underneath changed.

  **The name is the decision, and it is deliberately not `at`.** Symmetry with
  `memory_end` argues for `at`, and the verb each name attaches to is why that is wrong.
  On a tool whose verb is *end*, "at" can only mean the instant of the ending — the tool
  name has already fixed which event is being timed. On a tool whose verb is *record*,
  "at" attaches to the recording, so it reads as transaction time at least as readily as
  valid time. The same spelling on the two tools would name two different clocks, and a
  model that took the second reading would forge history with a correctly-spelled call
  that nothing downstream could detect. `true_since` cannot take that reading: a record
  is not "true since". The symmetry given up is one of spelling; the symmetry kept is one
  of meaning.

  **`recorded_at` is still not reachable from any tool, on purpose.** Valid time is a
  claim about the world and the caller is entitled to it. Transaction time is a claim
  about the *record* — when this system came to believe something — and a caller who can
  backdate it can write an audit trail nothing downstream can falsify. `true_since`'s own
  description says so, which is where a model meets the boundary rather than a changelog.

  **`true_until` closes the interval in the same call, and that is a correctness gain
  rather than a keystroke one.** A backfill of a finished fact written as a write plus a
  `memory_end` leaves the store answering the present-tense question with a value already
  known to be false for as long as the two calls are apart — and permanently, if the turn
  ends before the second one. An interval that ends before or exactly when it begins is
  **refused** rather than clamped, unlike `memory_end.at`: there the claim already exists
  and the instant is second-hand, so refusing would leave no way to close it at all; here
  both ends arrive in one sentence, and clamping would store a zero-length claim that is
  true at no instant, returned by no query and identical at the call site to a successful
  write — the original defect in a second costume.

  **A past-dated write ends what it displaces where the new value began**, not now — the
  reconciler's existing rule, now reachable: ending it at "now" would leave a window in
  which both values were true, which for a single-valued slot is two answers to one
  question. A write dated *behind* an existing later value is closed at that value's start
  and becomes history rather than news, so an import cannot rewrite the present.

  **A future-dated write is stored, in force from its instant, and says so.** It ends the
  current value at that future instant — so the old value keeps answering until then and
  the new one takes over — and the reply names both halves, because `added 1` beside a
  `memory_recall` that returns the *old* value is the outcome most easily mistaken for a
  call that did nothing, and the obvious retry is the same write with the argument
  removed.

  Omitting both arguments behaves exactly as before: one clock read, both axes, and a
  test pins it.

- **`memory_end` on the MCP server: the closure an agent could not ask for.** The core has
  had two closures since the axes were separated — `"ended"` means the world changed,
  `"retired"` means the record was wrong — and `forget()`, `delete()` and `supersede()` all
  take one. The MCP surface offered only `memory_forget`, which retires. So an agent
  closing out a fact that had genuinely stopped being true had to assert that the record
  had been an error, which it had not.

  Found by using the server on a real task. Two `memory_remember` calls recorded
  `quota_gate status "not installed"` and then `"installed"`; `status` is an unknown
  predicate and therefore multi-valued, so nothing was displaced and `memory_recall`
  returned both, adjacent, with no ordering signal. The only closure available would have
  written a false statement into the audit trail to stop the store contradicting itself.

  `memory_end` takes the same two addressing modes as `memory_forget` — `predicate` (with
  `subject`) for a whole slot, or `claim_id` for one value — plus an optional ISO-8601
  `at`, the instant the fact stopped being true, defaulting to now. `at` is what makes the
  tool worth having separately: a fact that stopped last Tuesday must close on Tuesday, or
  every later `as_of` and `valid_at` query reports a week of believing something already
  false. An instant before the fact began is clamped to its start rather than inverting the
  interval, and the reply reports where the closure **landed** rather than where it was
  asked for. A future instant is allowed, means the fact is true until then, and says so —
  otherwise the value goes on answering `memory_recall`, which reads as a failed call and
  sends a model back to `memory_forget`.

  **Two tools rather than a `closure` enum on `memory_forget`, and the argument is about
  where a model commits.** It picks a tool by name, from a list, before it opens a schema —
  and `memory_forget` already asserts one of the two answers, so a flag on it would be
  asking the model to overrule the word it had just chosen. Splitting them puts the fork at
  the point the choice is actually made, and matches the shape `delete`/`erase` and
  `forget`/`purge` already have in `core`: operations that mean different things get
  different names, not a flag. The discoverability cost of a second tool is paid off in
  each description, which names the other and states its own reading, so the only route to
  the wrong closure runs through a paragraph that points at the right one.

  Ending is `destructiveHint: true` like retiring, hidden on a read-only server like every
  other write, and reversible by an operator: the claim stays on disk, stays in
  `memory_history` — rendered `ended`, distinguishably from `retired` — and stays visible
  to `memory_search` with `as_of`.

  `memory_forget`'s own description said "storing the new value already retires the old
  one". It does not; it **ends** it, which is right for a change and wrong for a mistake.
  That sentence told a model a genuine correction was handled automatically when what was
  recorded was a world event, so it is now corrected rather than merely joined.

- **`neighborhood()`, `history()` and `paths_between()` resolve learned aliases on the
  probe.** Previously a probe carried no alias stamp, so `neighborhood("Big Blue")` folded
  deterministically and missed every claim stamped `ibm`.

  `paths_between()` resolves **both** ends, since both are probes and neither is more
  stamped than the other; `[]` from it reads as "not connected", which makes asking under
  the wrong name the quietest of the three failures. Where the two ends turn out to name
  one entity the answer is `[]` — the same answer `paths_between(x, x)` has always given,
  for the same reason. Intermediate nodes are **not** alias-resolved: an entity appearing
  as `big blue` on one hop and `ibm` on another still does not join.

  Resolving the probe *to* the canonical — the obvious fix — would have made it worse: a
  merge never re-keys the past, so the store holds claims under both spellings and taking
  only the canonical trades one half of the entity for the other. `EntityRegistry.probe_keys`
  returns **every** key naming the entity instead — the deterministic fold first, then the
  canonical, then sibling aliases — and the deterministic fold remains the fallback, so a
  probe with no learned alias behaves exactly as before. Nothing on disk is re-keyed; only
  the read is widened. Probes resolve under the reader's own `owner_key(scope)` and no
  further, so a merge in one tenant cannot redefine an entity for another.

- **`MEMVARA_EMBEDDER` on the MCP server, and its default is `hashing`.** `ServerConfig`
  had an `llm` lever and no embedder field, so `build_memvara` took whatever
  `default_embedder()` returned — a sentence-transformers model as soon as that package is
  importable, and `memvara[rerank]` installs one because a cross-encoder is one.

  Since `Memvara.__init__` fingerprints the embedder against the store, **installing an
  extra made the server refuse to open its own store at startup.** The error names the
  extra as the likely cause and tells the reader to pass the original embedder explicitly;
  through this door there was no way to. That unreachable remedy is what made it a bug
  rather than a rough edge.

  Values: `hashing` · `hashing:<dim>` · `local` · `local:<model>` · `auto`. They are
  spelled the way `EmbedderMismatchError` and `memory.db.embedder.json` already spell
  them, so an operator **copies** rather than composes — `written by hashing:384:3-5`
  becomes `MEMVARA_EMBEDDER=hashing:384`. An unknown value is a `ConfigError` at startup
  listing all five, matching `MEMVARA_LLM`.

  **`hashing` rather than `auto` is the fix; `auto` would only have been a workaround** —
  the defect is that the store's vector space was a property of the machine's package set,
  and only a named default removes that. A deployment with no extras that sets nothing is
  byte-identical to before: same class, same width, same `hashing:384:3-5` fingerprint.

  **A deployment that deliberately installed `local-embed` now fails at startup** with the
  dimension mismatch naming its own store's width, and recovers with
  `MEMVARA_EMBEDDER=local` (or `auto` for the exact prior behaviour). Nothing is damaged —
  the refusal happens before any write — and the CLI now catches that error and prints
  where to type the fix, rather than the traceback that was the original complaint.

- **`recall(include_history=True)`** appends, for each fact the call surfaced, the values
  it used to have — under their own header, after the live block.

  Found by running the thing end to end: an agent asked "what plan were they on before?"
  from a `recall()` prompt got the current value and no signal that the past was missing
  rather than absent. `history()` had always answered it, but only for a caller who knew
  to ask a second, differently-shaped question — which an agent reading a prompt cannot.

  **Only `ended` values are rendered, never `retired` ones.** That bound is why this is
  safe on a surface which deliberately refuses `states=`: an `ended` value is the fact's
  own past and we still believe it was true while in force, whereas a `retired` one is
  something we were wrong about, and putting that in a prompt is the un-delete the
  signature exists to prevent. A claim that ended and was later retired is `retired` and
  stays out. The filter is `state == "ended"`, never `state != "live"`, and a test holds
  all three states in one slot so the looser spelling cannot pass. See `SECURITY.md`.

  History is fetched once per fact slot, so a multi-valued predicate with four live
  values costs one lookup rather than four.

- **An opt-in cross-encoder reranker: `memvara.rerank`.** Off by default, and "off" means
  the stage does not exist — no import of a backend, no model, no network. A subprocess
  test asserts that and goes red if the backend is ever made an eager import.

  ```python
  from memvara.rerank import CrossEncoderReranker      # pip install 'memvara[rerank]'
  mem = Memvara("memory.db", read_reranker=CrossEncoderReranker(), read_rerank_top_n=20)
  ```

  Measured on LOCOMO's 1,531 evidence-labelled questions, vector leg pinned, identical
  candidates: **R@12 62.0 → 66.5 and R@1 30.5 → 44.9**, MRR 44.9 → 59.2. R@20 is
  unchanged at 67.4 and must be — reranking the top 20 can only reorder within it — so
  the whole effect is evidence moving *upward*, which is where a token budget spends.
  Every category improves; multi-hop R@1 more than doubles.

  Two results worth carrying: `BAAI/bge-reranker-base` is 12× the parameters of the
  default `ms-marco-MiniLM-L-6-v2` and scores **lower** on every metric at 5× the
  runtime, and the dependency-free `CoverageReranker` nets **−0.1** — it is a control
  that proves the gain belongs to the model rather than the stage, not a recommendation.
  The default stays `None` because a cross-encoder is roughly 84 ms per query against a
  ~3 ms search, which is a cost decision and no longer an accuracy one.

- **`bench/locomo.py --embedder {hashing,local}` and `--rerank-model ID`.** The harness
  never pinned its vector leg: it fell through to `default_embedder()`, which prefers
  sentence-transformers when installed. Since `memvara[rerank]` *installs*
  sentence-transformers, installing the extra in order to measure the reranker also
  swapped the embedder underneath the measurement, and the whole difference landed on the
  reranker. It now defaults to `hashing` — the configuration every published number was
  produced with — and prints the embedder in its report unconditionally. Every other
  bench in that directory already pinned one explicitly.

- **A three-state read filter: `states=`.** `Memvara.search`, `get_all` and `count`, their
  `ScopedMemvara` mirrors and the `AsyncMemvara` / `AsyncScopedMemvara` ones take
  `states=`, any non-empty subset of `("live", "ended", "retired")` — `Claim.state`'s own
  three words — defaulting to `["live"]`.

  It replaces arithmetic nobody could do with a boolean. One flag over three states can
  say "live" and "all of them" and nothing else, and the population it cannot name is the
  one a correction audit is made of:

  ```python
  mem.get_all(states=["retired"])   # everything we stopped believing, and nothing that
                                    # merely stopped being true
  mem.get_all(states=["ended"])     # the other half: still believed, no longer true
  ```

  Client-side filtering was not the way out. These reads are capped, so a filter applied
  after `limit` under-returns silently: `search` over-fetches `k * candidate_multiplier`
  and ranks those, so with twelve live claims and `k=1` the window is five and the audit
  comes back empty with nothing saying it was truncated.

  `include_invalidated` remains an **exact alias** — `False` is `["live"]`, `True` is all
  three — and is not deprecated and does not warn: `filterwarnings =
  ["error::DeprecationWarning"]` would turn a warning into a failure at every existing
  call site. Passing both raises, because there is no reading of the mix in which one of
  the two is not being ignored.

  **Asking for all three states is not the union of the parts.** `Claim.state` is absolute
  while the query is as-of, so the three do not tile the store — a claim recorded but not
  yet in force at `valid_at` is named by none of them. The complete set therefore compiles
  to the belief floor alone, which readmits that row and leaves the world clock nothing to
  constrain. That is exactly what `include_invalidated=True` has always meant, and it is
  now pinned by a test rather than left to be rediscovered.

- **`memvara.store.STATES`, `ClaimState`, `resolve_states`, `state_predicate` and
  `stored_state_predicate`.** The vocabulary and the SQL that selects it.

  `resolve_states(states=None, include_invalidated=None, *, default=("live",))` is the
  single place either spelling is interpreted, so no surface can invent its own reading of
  the older flag; it returns a canonical tuple in `STATES` order, so one requested
  population compiles to one string however the caller spelled it. `default=` is both the
  unflagged view *and* what `include_invalidated=False` means on that method — one
  parameter names both, so they cannot drift apart.

  `state_predicate(at, *, states=None, alias="")` is the general form of `live_predicate`,
  and it returns something that function could only document: the **axis behind each bind
  marker**, in order.

  ```python
  state_predicate("?")                      # ('(recorded_at <= ? AND ...)',
                                            #  ('known', 'known', 'valid', 'valid'))
  state_predicate("?", states=STATES)       # ('(recorded_at <= ?)', ('known',))
  ```

  A backend therefore binds by *reading* that list rather than by remembering an order,
  which makes the one silent error unwritable — a belief instant bound onto a world column
  answers identically to a correct one on every `as_of` call, because those pass the two
  axes equal. Every subset keeps the belief markers ahead of the world markers, so the
  discipline generalises instead of changing shape per subset.

  `stored_state_predicate(states=None, *, prefix="")` is the member of the family for a
  walk with no clock to read. `iter_claims` pages over rows rather than answering a
  question about a moment, so it filters the *stored* state — what `Claim.state` reports —
  which differs from `state_predicate` exactly where a timestamp is in the future: a claim
  retired next October is `retired` here and still believed there. It returns `""` for the
  complete set, meaning "no filter", so a paged scan drops the term instead of emitting a
  tautology.

  `live_predicate` and `_live_clause` are now the two-state aliases of these and are
  neither deprecated nor changed in meaning.

- **`SQLStore._state_clause(valid_at, known_at, states=None, alias="")`** — the
  parameterised form of `state_predicate`, and the method every read filter in a SQL
  backend routes through. It is **the binding site**: the only place in this repository
  that binds the state predicate's markers, and `_live_clause` is now this with the
  two-valued alias applied.

- **`stats()["ended_claims"]`** — claims the world moved past and we still believe.

  It was the largest non-live population and the only one with no key, and it is **not
  derivable**. `claims - live_claims - invalidated` does not give it: that residual also
  contains claims in no state at all. Nor is it `valid_to IS NOT NULL`, which counts a
  claim that ended and was *later* retired a second time, that row already being inside
  `invalidated`. The state predicate excludes it from `ended_claims`, so the two
  populations are disjoint.

  On a store with one live claim, one ended, one ended-then-retired and one scheduled for
  next year — `claims=4, live_claims=1, ended_claims=1, invalidated=1` — both cheap
  spellings give 2 and both are wrong. The counts still do not sum, and the leftover is no
  longer the ended rows but the scheduled one; `claims` is the only total that covers
  everything.
- **`AsyncMemvara.scope()` and `AsyncScopedMemvara`.** The async facade was the one of
  the three that could not bind a scope. It was documented as a deliberate omission on
  the grounds that every method there already takes the four scope keywords, so nothing
  was unreachable — which was true and beside the point. `ScopedMemvara` does not exist
  to make anything reachable; it exists so the four keywords are written once instead of
  on every line, because the call site that repeats them is the one that eventually
  writes one user's fact into another user's scope. That argument is *stronger* for the
  async facade, which exists for servers, where one handle per request per user is the
  shape and where a mistake is somebody else's data.

  ```python
  amem = AsyncMemvara(Memvara("memory.db"))
  bob = amem.scope(user="bob")          # not a coroutine: it binds four strings
  await bob.add("I live in Oslo")
  ```

  `scope()` is the only method on either async class that is not awaitable, because it
  touches no store. The view mirrors `ScopedMemvara` exactly — same methods, same
  arguments minus the scope keywords, plus `bind()`, minus `close`/`reembed`/`scope`,
  which are not scoped operations. `unscoped` reaches the `AsyncMemvara` for those (going
  through `memvara.close()` instead would put an fsync back on the loop thread).

  The suite checks the surface by introspection in both directions — the view must cover
  `AsyncMemvara` and it must cover `ScopedMemvara` — and derives what a scoped view is
  allowed to omit from the synchronous pair rather than from a hand-written list, so
  none of the four classes can gain a method that the other three quietly miss.

- **`memvara.store.live_predicate(at="?", *, include_invalidated=False, alias="")`** —
  the liveness predicate as SQL text, built without a store instance. `at` is the SQL
  *expression* for the instant and is substituted at every axis: a bind marker (`"?"`,
  `"%s"`) or a server clock (`"now()"`). It returns the parenthesised clause;
  `SQLiteStore._live_clause` is now that call plus the binding.

  It takes one expression rather than one per axis on purpose. Every caller that cannot
  reach a store is counting *now*, and two markers would let one bind the belief instant
  onto the world columns — the single error a diagonal query cannot reveal, since
  `valid_at == known_at` answers the same either way. Where markers are used the four
  bind in the order **known, known, valid, valid**, and `_live_clause` is the only place
  in this repository that performs that binding.

  A function rather than a constant because the paramstyle and the join alias both vary;
  a module-level function rather than a method on `SQLStore` because the copy that
  motivated it samples a tenant through a caller-supplied raw connection and has no
  instance to borrow a builder from.
- **`close=` on the four writes that end a claim**, so both readings are expressible and
  neither is guessed: `remember`, `supersede`, `forget` and `delete`, on `Memvara`,
  `ScopedMemvara` and `AsyncMemvara`, plus `Reconciler.apply`, `WritePipeline.assert_claim`
  and `compat._notes.write_note`. It takes the two words `Claim.state` already uses.

  `remember` and `supersede` default to `"ended"`: a new value is news about the world.
  `forget` and `delete` default to `"retired"`: forgetting is something the holder of a
  memory does, and neither call names a successor, an end date, or any evidence that
  something changed out in the world — so closing valid time would assert a world event
  on the caller's behalf. An unknown value raises rather than resolving to either, since
  the two mean opposite things about whether a stored fact was ever true.

- **Two independent time axes: `valid_at` and `known_at`.** Bitemporal data answers four
  questions and this library could express one of them. `as_of` moves both clocks to the
  same instant, so it only ever asked "what did we believe *then*, about *then*" — and the
  reading it cannot reach is the one bitemporality exists for. A correction that arrives
  in August about June is invisible to `as_of=June`, because that call rewinds the belief
  clock past the correction it is asking about.

  ```python
  mem.get_all(valid_at=T)   # what we believe today about how the world was at T
  mem.get_all(known_at=T)   # what we believed at T, about the world as it is now
  mem.get_all(as_of=T)      # both clocks at T — unchanged, and still correct
  ```

  Every read that took `as_of` takes all three: `search`, `get_all`, `count`, `history`,
  `why`, `produced`, `neighborhood`, `paths_between`, on `Memvara`, `ScopedMemvara` and
  `AsyncMemvara` alike. `as_of` is **exact sugar** for `valid_at=known_at=T` — every
  existing call, test and benchmark is untouched — and passing it alongside either axis
  raises rather than quietly picking one, because there is no reading of the mix in which
  one of the two is not being ignored.

  On the three *record* reads — `history()`, `why()`, `produced()` — an unset axis means
  "no filter" rather than "now". A timeline whose default was now would drop every
  superseded version, which is the whole content of a timeline. `history(known_at=T)` is
  the audit query that was missing: the trail *as it looked* on T, which for a slot
  corrected later is a different document from the one you would read today.

  `include_invalidated` is untouched and still lifts end-of-life. One consequence is now
  documented rather than implicit: it lifts the whole valid-time interval, not only its
  end, so under that flag `valid_at` has no effect. The belief floor never lifts.

  Recency decay follows `known_at`, not `valid_at` — it asks how long ago we last heard
  something, which is a question about the belief clock. Traversal now pins the
  `(valid_at, known_at)` *pair* before its first hop, so the one-instant guarantee is
  unweakened: one clock read fills both defaults, and every hop of a walk sees the same
  pair.

- **Multi-hop traversal** — `Memvara.neighborhood(entity)` and
  `Memvara.paths_between(source, target)`, both returning `list[Path]`, plus
  `Store.adjacent()` and `memvara/retrieve/traverse.py`. The store has been a labelled
  directed graph since entity resolution landed — claims are `(subject, predicate,
  object)` and the fold makes every spelling of a name one identity — and nothing could
  query it transitively. "Where does Alice work" was one lookup; "who does Alice's
  manager report to" was not expressible at any cost.

  **Every edge on a path is evaluated at one `as_of` instant**, pinned before the first
  hop. This is the property the feature exists for. A search-then-search agent loop with
  a write landing between its two reads will report a chain that was true at no instant —
  `bench/multihop.py` demonstrates one, where the write retired hop 1 and created hop 2 —
  and traversal returns nothing at every instant. Negative polarity is never walked as a
  link, scope is checked on every hop with `Scope.sees`, and the score is the product of
  confidence and per-predicate recency damped 0.75 a hop, so a path can never outscore
  its own prefix.

  Honest about where the value is: at two hops a plain search-then-search loop already
  reaches 96.3% on a synthetic set, so recall alone barely justifies this. At three hops
  the loop collapses to 4.7%, against 34.7% for traversal at its defaults and 48.7% with
  `min_hops`. LOCOMO's `multi-hop` category is **not** transitive multi-hop — its
  questions are single-fact lookups — so the measured 36% there cannot be improved by
  this, and is not claimed to be.
- **`Path` and `Edge`** (`memvara.retrieve`) — a path carries its nodes, the spellings
  actually stored, each claim and the direction it was walked, so every hop goes to
  `why()`. A path the caller cannot inspect is an answer they cannot check.
- **Windows is actually supported.** It was listed in CI and had never run there; the
  first run reported 99 failures. See *Fixed*.
- **Token accounting on the write path** — `WriteReceipt.tokens_in` / `tokens_out`,
  `ImportReceipt.tokens_in` / `tokens_out`, and the `write.tokens_in` /
  `write.tokens_out` series. `write.llm_calls` was the only cost signal and it cannot be
  billed on: providers charge per token, and a one-line turn and a 40,000-token document
  are both exactly one call, so the ratio between calls and spend is unbounded. Input and
  output are separate because they are priced separately, usually several-fold apart.
  On the receipt as well as in telemetry for the reason `llm_calls` is: a cost a caller
  can only discover by configuring a metrics backend is a cost most callers never
  discover.
- **`LLM.Usage` and `LLM.reports_usage`** (`memvara.llm.Usage`). A backend that can report
  usage advertises it and fills a **caller-allocated** accumulator passed as `usage=`.
  Caller-allocated rather than a `last_usage` attribute because `pipeline.py` deliberately
  runs the model round trip outside the store transaction, so two `add()` calls can be
  inside `extract()` on one backend at once — shared mutable state would bill one caller
  for the other's tokens, intermittently. One accumulator spans a whole write, including
  the predicate acquisition an extraction triggers, because the unit billed is the write
  and not the round trip.

  **Backwards compatible**: the write path only sends `usage=` to a backend that sets
  `reports_usage`, so an implementation written against the older three-argument
  signature keeps working untouched and simply publishes no token series — the same
  courtesy `classify_predicate` still gets. `AnthropicLLM` and `OpenAILLM` report; a
  response whose usage block is missing or unreadable records **nothing rather than a
  zero**, because a call that reached a provider consumed something and a run of zeros
  would understate a bill while dragging a fleet-wide average toward it.
- **`write.extract_ms`** — the model round trip timed on its own. Extraction time was
  previously only recoverable as `write.latency_ms` minus `write.lock_held_ms`, and a
  difference of two aggregates is not a distribution: percentiles do not subtract, so
  that arithmetic had a mean and no recoverable p99, which is the shape worth alerting
  on. Includes the call that raised — excluding it makes the p99 *improve* during a
  provider outage. Emitted only when a model was actually consulted, so a `NullLLM`
  deployment reports no series rather than a series of zeros.

### Changed

- **`Store.erase_claim` returns per-table counts instead of a `bool`.** The same four keys
  `purge` returns — `claims`, `episodes`, `embeddings`, `entities` — so the two erasure
  paths evidence themselves the same way. Of the two it was the weaker witness, and it is
  the path an erasure request naming one memory actually takes. A missing id returns **all
  zeroes rather than an absent key**, so a caller totalling an erasure campaign never
  special-cases it; `counts["claims"]` is 0 or 1 and carries what the boolean carried.

  **`Memvara.erase()` deliberately still returns `bool`.** Widening it would change a
  published v0.1.0 signature from a flag to a mapping, and every `if mem.erase(id):` in
  existence would start taking the branch unconditionally, because a dict of zeroes is
  truthy. A caller wanting the evidence calls `store.erase_claim` or `purge()`.

- **The `Store` read path takes `states` alongside a widened `include_invalidated`.**
  `candidate_ids`, `lexical_search` and `vector_search` now take
  `states: Collection[str] | None = None` and `include_invalidated: bool | None = None`;
  `None` on the flag means "not passed", and passing both raises. `iter_claims` gains
  `states` as a keyword while `include_invalidated` stays positional there, because it
  always was — and its unflagged view remains `("live", "ended")` rather than live-only.
  That default is load-bearing: `reembed()` walks this, and narrowing it would silently
  stop re-encoding every superseded version in the store.

  The episode reads take neither. Episodes are not bitemporal — nothing retires or
  supersedes them — so there is no end-of-life to lift.

- **`WriteReceipt.invalidated` → `closed`, plus `ended` and `retired`.** The field holds
  the claims a write closed out, and after the closure split that is claims on *either*
  clock: `close="ended"` puts still-believed claims in it, `close="retired"` puts
  no-longer-believed ones. One name could not say which, so every consumer had to
  re-derive it from `Claim.state` — and of the three that existed, two did not, and
  called every closure a retirement.

  ```python
  receipt.closed        # what this write closed out, either clock
  receipt.ended         # the world moved past these  — still believed
  receipt.retired       # we stopped believing these
  receipt.invalidated   # the old name, same list object, removed at 1.0.0
  ```

  `ended` and `retired` are derived from `Claim.state` rather than stored, so they cannot
  disagree with the claims themselves. The alias raises **no** `DeprecationWarning` on
  purpose: `filterwarnings = ["error::DeprecationWarning"]` in `pyproject.toml` would
  turn a warning into a failure at every existing call site, including this package's own
  write path.

- **The MCP server distinguishes the two closures.** `memory_add` and `memory_remember`
  reported `retired N` for every claim a write displaced — so a supersession, which is
  the common case and which *ends* a claim, was announced to the model as a correction.
  The same server rendered that claim as `ended` under `memory_history` and used
  "retired" correctly under `memory_forget`, leaving three names for two events on one
  transport. The summary line now carries both counts, and each displaced claim is
  listed with its own closure and timestamp:

  ```
  added 1, ended 1, retired 0, already-known 0, no-fact 0 (0 model call(s))
  + [cl_44b2c5ad486f491d9d43] user lives in Lisbon
  - [cl_047bac579e6d4ed680cc ended 2026-08-13 06:58Z] user lives in Berlin
  ```
- **The `Store` protocol speaks in two axes; `as_of` survives on the facade only.**
  Every protocol method that took `as_of` now takes `valid_at` and `known_at`, both
  keyword-only: `competing_claims`, `adjacent`, `candidate_ids`, `lexical_search`,
  `vector_search`, `episode_candidate_ids`, `lexical_search_episodes`,
  `vector_search_episodes`. Keyword-only is the point — they replaced a positional
  argument, and a call still passing an instant third would otherwise be silently
  reinterpreted as `valid_at`, which is a wrong answer with no error.

  A SQL-backed store also implements the new `SQLStore` protocol
  (`_live_clause(valid_at, known_at, include_invalidated, alias="")` and
  `_happened_clause(valid_at, known_at, alias="")`). It is deliberately a *second*
  protocol rather than a widening of `Store`: those two are SQL generation, and `Store`
  promises a Qdrant or LanceDB backend can implement it without them. `_happened_clause`
  takes both axes because a turn's single `ts` is its `valid_from` and its `recorded_at`
  at once, so the claim rule collapses to `ts <= min(valid_at, known_at)` rather than
  that bound being chosen.

  Third-party stores must update their signatures; third-party *callers* of the facade
  are unaffected. Pre-`1.0.0`, per the note at the top of this file.
- **`Store.invalidate` and `Store.set_valid_to` stay in the protocol, and the engine
  calls neither.** Every write that ends a claim now goes through `types.close_out` plus
  `put_claim`, because closing a claim moves exactly one clock and neither method can
  express that: `invalidate` writes `invalidated_at` and `invalidated_by` in one
  statement — that pairing *is* the `Reconciler._retire` bug under **Fixed**, written
  into a signature — and `set_valid_to` writes no pointer at all. They are kept because
  they are the protocol's only single-statement writes, because `set_valid_to(id, None)`
  **reopens** an interval and no write path can (`close_out` only ever moves an end
  earlier), and because both store suites use them to build fixtures. Their docstrings now
  say which of the two clocks each one stops, and a test refuses a store whose targeted
  writes are called from any engine path — the row a mistaken caller leaves behind is
  almost right, and it is the extra column that is wrong.
- **`Store.stats` states that its claim counts do not sum.** `live_claims` is the full
  predicate; a backend that "corrects" the arithmetic has reintroduced the conflation.
  (`ended_claims` joined them later in this release — see *Added*.)
- **`Store.adjacent` takes `scopes`, and implementations must apply it inside `limit`.**
  It shipped without one, with `GraphTraverser` filtering the page afterwards and
  re-asking ten times wider on starvation. That was unsound rather than slow: on a tenant
  two people share, another user's claims about the same entity fill the page and the
  caller's own edges are cut before the filter can keep them. Measured with 20 readable
  claims about one hub, 15,000 competing claims returned 19 and 40,000 returned **8**,
  with nothing saying the answer was partial and its size set by a *different* user's
  write volume. The retry was deleted rather than tuned, because no multiplier is
  correct: a filter and a limit cannot be split across two layers and still give a
  correct top-k. Also 44x faster at 15,000 competing claims, since the rows are no longer
  fetched to be discarded.
- **SQLite schema v6** — `claims.subject_key` / `object_key` with indexes. `fact_key` and
  `value_key` both hash the predicate in, so no existing index could answer "which claims
  touch entity X" in either direction. Backfilled on first open by one statement: **0.62 s
  at 100k claims, 9.9 s at 1M**, once. Lazy backfill was rejected because `''` is a real
  stored key, so an unfilled column would be indistinguishable from "mentions nothing"
  and pre-v6 claims would silently answer "not connected".

### Fixed

- **Two more tool descriptions called one closure by the other's name.** `memory_forget`'s
  is fixed in the `memory_end` entry above; these two were still standing after it.
  `memory_remember` said an exact predicate lets the store "*retire* the previous value" —
  it **ends** it, and that sentence was on the one tool whose whole job is writing the
  replacement. `memory_history` described every past value as "*retired*", though
  `_history` renders `_state()`, which emits both words, so supersession — the common case
  — was mislabelled to every model that read it.

  This is the same bug `_receipt_summary`'s docstring was written about ("a model reading
  its own memory tool had three names for two events"), now on its third and fourth
  instance: that fix corrected the receipt line, `memory_end` corrected `memory_forget`,
  and neither swept the rest. So two guards now exist rather than a third correction —
  one asserting every handler reads every property its own schema declares, and one
  asserting no description uses a retire-word for an operation that ends or the reverse.
  Both were confirmed to fail against the pre-fix code before being kept, and the second
  one is what found these two.

- **A fact's past no longer outlives the fact under a budget.** `recall(include_history=…)`
  built its past values in a flat list that was not index-aligned to the claims, so a
  budget that dropped a note could leave that note's history rendered beneath a fact no
  longer there.

- **Superseding a claim no longer records it as an error.** `Reconciler._retire` closed
  *both* clocks when one value replaced another. `valid_to` was right — Berlin stopped
  being true when Lisbon began — but `invalidated_at` means *we no longer believe this
  record*, and the record was never wrong. Every superseded claim in every store this
  library wrote was marked as a mistake.

  The consequence was that one of the two readings the axes had just gained did not work
  at all: **"what do we now believe was true in June" returned nothing on any history the
  write path produced.**

  ```python
  mem.remember("user", "lives_in", "Berlin", valid_from=J23, recorded_at=J23)
  mem.remember("user", "lives_in", "Lisbon", valid_from=J26, recorded_at=J26)
  mem.get_all(as_of=MID)      # ['Berlin']  — worked, and hid the bug
  mem.get_all(valid_at=MID)   # []          — now ['Berlin']
  ```

  `as_of` kept answering the whole time, because it rewinds the belief clock past the
  supersession and so never reads the stamp that was wrong. `valid_at` worked only on
  stores built by calling `store.put_claim` directly — which is what
  `tests/test_bitemporal.py`'s fixture did, and its docstring said why.

  The rule now, one line: **closing valid time says the world changed; closing
  transaction time says the record was wrong, and no write asserts both.** Supersession
  and retraction are always the first kind — the reconciler is told "here is the new
  value", never "the old one was a mistake" — so they leave `invalidated_at` unset,
  keep `invalidated_by`, and produce `Claim.state == "ended"`. `retired` now means what
  its name says.
- **A later retirement re-dated the supersession that preceded it.** `why()`'s
  `superseded` list read `invalidated_at` when the row had one, which dates a different
  event: when we stopped believing the *predecessor*, not when the successor displaced
  it. On a row carrying both closures those are months apart — Berlin ended in August
  when Lisbon replaced it, was deleted in October, and `why(Lisbon, known_at=September)`
  then reported nothing superseded. An October write silently changed what the audit
  said about September, in the method whose promise is that the trail survives, by the
  operation documented as the reversible one. The instant is now the successor's
  `recorded_at` throughout — the row that carries the moment we decided — which can only
  move a supersession's date earlier and so never drops a link a dated view used to
  show. Double-closed rows became an ordinary shape when the closures split, which is
  why this surfaced now.
- **The vector index could not open on Windows at all.** `os.pread`/`os.pwrite` are
  POSIX-only and Python provides no equivalent there, so every store with a `.vecs`
  sidecar raised `AttributeError` — 95 of the 99 failures in the first CI run, which is
  one missing function rather than 95 bugs. Now `lseek` + `read`/`write`, as a single
  code path rather than a `hasattr` branch: a fallback only one platform exercises is a
  fallback nobody tests.
- **A date before 1970 was a write the store accepted and could not read back — on
  Windows.** `_ts` clamped only the upper bound, hard-coded to the POSIX year-9999 limit.
  Windows' CRT stops at year 3001 *and* rejects negative timestamps outright, so the exact
  defect the clamp exists to prevent — one accepted write permanently breaking every later
  read of its scope — was alive at both ends. Both bounds are now probed from the C
  library rather than assumed. Surfaced by an ordinary decay test dating a claim 600 years
  back; on POSIX the floor is year 1, so a suite at 100% coverage on three platforms never
  saw it.

## [0.1.0] — 2026-08-10

First release. The sections below are the whole history to date, kept rather than
flattened: several of these entries are the searchable record of a specific defect, and
"initial release" would erase exactly the detail worth keeping.

### BREAKING

Nothing to break — this is the first published version. The entries below describe
changes made against unreleased code and are recorded because they document behaviour
someone reading the store's semantics needs to know is deliberate.

- **`get()` and `why()` are now scope-checked by the same rule as `get_all()`.** They
  authorized with `Scope.contains`, where an unset field is a wildcard reaching
  *downward*; enumeration uses `Scope.ancestors()`, which reaches only upward. The two
  disagreed in four of seven scope shapes, so a handle could `get()` a claim that
  `get_all()` on the identical handle would not return — and with agents isolated by
  `agent=`, a session-scoped handle could read a sibling agent's claim by id. Ids are not
  secret: receipts, `invalidated_by` pointers, results and logs all leak them.
  `get(id)`/`why(id)` now return `None` when the claim was written at a **deeper** scope
  than the reader's handle. `forget()` and `history()` keep the downward reach on
  purpose — a `fact_key` ignores agent and session, so a user-level `forget` is meant to
  retire what its sessions wrote.
- **The vector matrix header changed** from `ENGRMVEC` to `MEMVAVEC` with the rename. No
  action needed: an unrecognised magic is already treated as a stale file and the matrix
  is rebuilt from SQLite. Costs one O(n) rebuild the first time an existing store opens.

### Changed

- **Renamed `engram` to `memvara`** — package, class (`Engram` → `Memvara`), env vars
  (`ENGRAM_DB` → `MEMVARA_DB`), console script (`memvara-mcp`) and every identifier.
  Two reasons, both found during Phase 8 prep. `pip install engram` already resolved to
  an unrelated MIT rendering/vision library, so the name was not merely unregistered but
  actively pointing at someone else's code and `twine upload` would have been rejected.
  And `engram` is the standard neuroscience term for a memory trace, which makes it
  *descriptive* of the product's own function — the weakest and hardest-to-defend
  trademark class. `memvara` is coined, is a fanciful mark, and is verified free on PyPI,
  GitHub and npm.
- **Model-backend validation is now shared** (`memvara/llm/_shape.py`). It was private to
  `anthropic.py`; a second backend reimplementing those rules would drift, and the drift
  would show up as differently-shaped claims in one store depending on which model was
  configured the day a turn was written. `anthropic.py` went 296 → 127 lines and is now
  transport plus response shape only.

### Added

- **`Memvara.produced(episode_id)`** — `why()` run backwards: which claims a turn
  produced. Cheap now that a reverse provenance index exists, and it had no public door.
  Scope-checked with `Scope.sees`, so a session handle cannot read what a sibling agent
  derived from a shared turn.
- **LangGraph adapter** (`memvara[langgraph]`). The best-fitting framework interface of
  the four: `BaseStore` hands over the query text natively *and* `put(namespace, key,
  value)` supplies all three parts of a triple, so an item is stored as one claim **per
  field** and changing `city` retires exactly `city`. Per-field contradiction resolution,
  which the CrewAI adapter cannot do because its unit of memory is a sentence with no
  subject or predicate in it.
- **`Store.erase_episode(episode_id, *, cited=False)`** — the turn a retention rule has
  to reach and `erase_claim` cannot. `erase_claim(sources=True)` finds a turn only
  *through* a claim, so a turn the extractor found nothing in ("ok thanks") was
  unreachable by any per-claim erasure and accumulated forever, with `purge` far too
  blunt as the alternative. Refuses a cited turn by default, because erasing it leaves
  `why()` resolving to nothing.
- **`Claim.state`** — `live` / `ended` / `retired`, deliberately absolute rather than
  relative to an `as_of`. Three surfaces had derived it independently.
- **A SQLite floor.** `RETURNING` needs 3.35 and every `set_embedding` runs it, while
  `requires-python = ">=3.10"` admits builds linked against 3.31. Checked at construction
  instead of failing on the first vector write.

- **`OpenAILLM`** — the `memvara[openai]` extra has been declared since the first commit
  and shipped no adapter. Chat Completions with `strict: true` structured output.
  Refusals (`message.refusal`) are handled explicitly, because reading `content` alone
  turns a declined request into a silent empty extraction.
- **`LICENSE`** — Apache-2.0 was declared in `pyproject.toml` and the README with no
  license file present.
- **CI** (`.github/workflows/ci.yml`) — Python 3.10–3.13 on Linux, plus 3.13 on macOS and
  Windows. A separate job gates coverage at 100%, and a third installs the package with
  no extras and imports every module, so an accidental top-level SDK import cannot pass.
- **`docs/ROADMAP.md`** — phases 4–8 and the monetization argument.

### Fixed

- **One accepted write permanently broke every later read of its scope.**
  `valid_to=datetime.max` stored fine and every subsequent `get_all()`/`search()` over
  that claim raised `year 10000 is out of range`: `datetime.max.timestamp()` is
  253402300800.0, float64 has no precision left there, so the value rounds *up* onto it
  and `fromtimestamp` cannot invert it. The write returned success and the damage was
  deferred, with nothing pointing at the row that caused it. `_ts` now clamps one ulp
  down — a timestamp the float could not represent anyway.
- **`remember(sources=…)` returned a receipt saying it stored no turns**, while the turn
  was on disk and the claim cited it. Anything reading `episode_ids` to evidence what a
  call wrote — a governance audit entry, an importer reconciling itself — evidenced
  nothing.
- **`remember(sources=[Episode(...)])` filed the turn under tenant `"default"`, and
  `purge()` then left it on disk.** `Episode.scope` defaults to `Scope()`, whose tenant is
  the literal `"default"`, so the documented way to attach provenance wrote raw user text
  into another tenant while its claim landed in the right one — and an erasure of that
  user reported `episodes: 0` with the sentence still there. Nothing surfaced it, because
  `get_episode` is unscoped so `why()` kept resolving. A caller-built episode that names
  no scope now adopts its claim's. **Existing stores may already hold orphaned turns**;
  `docs/UPGRADING.md` carries a detection query, and what it means for an
  erasure already answered.
- **`forget()` returned stale claims** — every one reported `invalidated_at=None` and read
  as live while the same row re-read from the store read as retired.
- **`remember(**meta)` accepted `salience_base`**, which the next `consolidate()` turned
  into a permanent 5.0 ranking override reachable through no documented argument. Reserved
  keys are now rejected at the boundary.
- **`iter_claims`/`iter_episodes` re-sorted the whole matching set once per page.** A
  plain `tenant=?` is indexable, so SQLite chose an index and then a temp b-tree to get
  back into rowid order — for every page. `iter_episodes` over one tenant, which is what
  `reembed()` walks: 26.7 / 169.1 / 626.6 ms at 5k / 20k / 50k → 17.4 / 69.2 / 173.3.
- **A backdated supersession left two live values for a single-valued predicate.**
  `Reconciler._retire` stamped the transaction instant on both time axes, so learning
  today that someone moved in July closed the old value *today* — leaving it valid across
  a window in which its replacement was also valid. `valid_to` now comes from the new
  claim's `valid_from`, clamped so it can never precede the victim's own `valid_from`.
  Invisible on any non-backdated write, which is why 1,653 tests passed over it; it
  affected imports and replays, which is exactly where bitemporality earns its keep.

## Wave 3

### Added

- **Entity resolution** (`memvara/entities.py`). `entity_key()` is a pure fold applied
  before any key exists, so `Acme`, `Acme Corp` and `acme, inc.` are one identity.
  Measured over 258 writes: 98.1% resolved by fold, zero model calls, 41 surface forms to
  the 9 real entities. The LLM path is opt-in and unset by default.
- **Per-claim erasure** — `store.erase_claim`, `Memvara.erase(claim_id, sources=False)`.
  Distinct from `delete()`, which retires.
- **Telemetry** (`memvara/telemetry.py`). A `Recorder` protocol, default `None` rather than
  a no-op object. All six silent failure modes have a live series. Unset costs +0.8% on
  write and −0.4% on read against a control with the emission points deleted.
- **`AsyncMemvara`** (`memvara/aio.py`) — each public method over `asyncio.to_thread`.
- **`Memvara.supersede`**, **`remember(sources=, text=, extractor=)`**, **`get`**,
  **`count`**, **`reset`**, **`scope`**.
- **`backfill_entities()`** — dry-run by default, for applying a late alias to history.

### Changed

- **Reads no longer queue behind writes.** Per-thread read connections, and the slow half
  of a write (near-duplicate encode, model call) moved outside the transaction. Reads
  during a 20k-claim consolidation sweep: 1,470 → 13,728 completed, p99 30.4 ms → 2.01 ms,
  idle read latency unchanged.
- `Memvara.add`'s outer batch narrowed to the indexing half — it had been holding the write
  lock across the whole call and defeating the hoist end to end (2 → 1,030 reads during a
  1 s extraction).

### Fixed

- The mem0 compat layer leaked memvara's internal bookkeeping keys as caller metadata.
- `Memory(on_delete="erase")` refused rather than erasing; it now performs a real erasure.
- An import crash between a retirement and its replacement could leave a note slot empty.

## Wave 2

### Added

- **MCP server** (`python -m memvara.server`) — eight tools over JSON-RPC 2.0 stdio, no SDK
  dependency. `consolidate`, `purge`, `reset` and `erase` are deliberately absent.
- **mem0 compatibility** (`memvara.compat.Memory`) and the **`history.db` importer**, which
  replays mem0's own mutation log into a queryable bitemporal history at zero token cost.
- **Retrievable episodes** — `search(include_episodes=True)`, down-weighted and capped.

### Changed

- **Spacing effect.** Storage strength (`salience_base`) separated from retrieval strength,
  with reinforcement bumping inversely to retrievability. A daily-mentioned fact went from
  decaying to a 0.05 floor to rising to a 5.00 ceiling.
- **Windowed consolidation** — commits every 500 rows instead of one transaction over the
  whole sweep, which had been locking out the store's own writes.

## Wave 1

### Added

- Bitemporal `Claim` model, deterministic contradiction resolution keyed on
  `(subject, predicate)`, hybrid BM25 + vector retrieval fused by RRF, tiered write path,
  consolidation and decay, `why()` provenance, scope hierarchy.
- mmap-backed vector index with cross-process coherence.

### Fixed

- **Predicate explosion** — resolution plus alias merging took a simulation from 31 live
  predicates to 6, and 6 employers to 1.
- **The FTS index was keyed on an `UNINDEXED` column**, making N writes over N rows O(n²)
  and dominating consolidation at 80% of its time. Consolidation went 4.8 s → ~460 ms at
  8k claims.
