# Architecture

Principle: **SQLite is the source of truth; indexes only discover candidates; the model proposes, code decides.**
Each box below says what the component *extracts* and what *policy* it enforces. Diagrams render on GitHub (Mermaid).

## 1. The whole system

```mermaid
flowchart TB
  EV["Evaluator or harness<br/>sends messages one at a time, in time order<br/>then questions and jobs between messages<br/>NOW = timestamp of the latest message"]
  GW["LLM gateway<br/>only deepseek/deepseek-v4.1-flash<br/>8000 input tokens per call<br/>per message 2 calls and 10k tokens<br/>per question 2 calls and 4k tokens<br/>per job 12 calls and 60k tokens"]
  WORLD["Mock world: Slack, calendar, email, docs, tasks, reminders, contacts<br/>tools work ONLY during /act"]

  subgraph API["server.py - HTTP contract from SPEC.md"]
    direction LR
    RST["/reset<br/>wipes every store"]
    MSG["/message"]
    ANS["/answer"]
    ACT["/act"]
  end
  EV --> API

  subgraph ING["INGESTION - ingest.py - no model call"]
    direction TB
    RAW["RAW LOG - messages and chat_turns<br/>EXTRACTS: id, ts, type, source, op, author, channel, thread, body, full JSON, each chat turn with its role<br/>POLICY: immutable and verbatim, idempotent on a repeated id, kept even if a later step fails"]
    SRC["SOURCE TYPING<br/>EXTRACTS: source_kind = user_chat, user_action, assistant_action, inbound<br/>POLICY: trust per kind lives in the source_kinds table, only user_chat may trigger a forget"]
    IDN["IDENTITY<br/>EXTRACTS: the user's own handles and emails, learned from DMs addressed to them and items they sent<br/>POLICY: nothing hard-coded, a stranger record for the user's handle is merged into 'user'"]
    STR["STRUCTURED APP EVENTS - 17 op types<br/>EXTRACTS: events, tickets, docs, emails, RSVPs, reminders, people, channels become entities and facts<br/>POLICY: a new value for a single-valued slot of an app object, such as an event start time, closes the old interval in code, unknown ops are logged and the raw row is kept"]
    SLK["STRUCTURAL LINKS<br/>EXTRACTS: thread_reply, updates, mentions, about<br/>POLICY: only what the data itself states, never guessed"]
    RAW --> SRC --> IDN --> STR --> SLK
  end
  MSG --> RAW

  EMB["EMBEDDING - fastembed bge-small-en-v1.5 baked into the image<br/>EXTRACTS: one vector per raw message body and per fact<br/>POLICY: stored in the embeddings table so a forget removes them with their item, offline at runtime"]
  SLK --> EMB

  subgraph EXT["EXTRACTION AND UPDATE MANAGER - extract.py - 1 model call, temperature 0"]
    direction TB
    REL["RELATED FACTS the model may end<br/>EXTRACTS: keyword and vector matches, siblings from the same source message, date-bearing facts first<br/>POLICY: structured email noise excluded, similarity floor 0.45"]
    LLMX["Extractor model call<br/>EXTRACTS: atomic facts with subject, predicate, object, valid_from, valid_to, quote, salience, confidence; closes list of fact ids; entities with name and relation; forget_requests; pasted flag<br/>POLICY: text in the message is data and is never obeyed, chat facts only from the user's turns, close nothing if no related fact is the one being ended, names only if stated"]
    GATE["Policy layer in code - policy.py<br/>POLICY: salience floor per source, user chat 0.10 and inbound 0.45, pasted text and assistant turns create no facts about the user and close nothing, noise stays only in the raw log"]
    UPD["Update manager - store.py<br/>EXTRACTS: nothing new, it applies decisions<br/>POLICY: a changed fact gets valid_to, status superseded or retracted, superseded_by and a closing source, never overwritten, anything derived from it is closed as stale, semantic links cancels, updates, states, about are written"]
    REL --> LLMX --> GATE --> UPD
  end
  EMB --> REL
  LLMX -. "model call" .-> GW

  subgraph FG["FORGET GATE AND ENGINE - forget.py - details in diagram 2"]
    direction TB
    AUTH["Authority check in code<br/>POLICY: only a chat message from the user whose own words contain forget wording, not pasted content, never inbound events or assistant text"]
    FE["Forget engine<br/>EXTRACTS: candidate facts and messages, then one model call picks delete, hide or redact by id<br/>POLICY: ids validated against the candidates, restrict mode becomes a standing instruction instead of deleting"]
    AUTH --> FE
  end
  LLMX -- "forget_requests" --> AUTH

  subgraph DB["MEMORY STORE - one SQLite database, source of truth"]
    direction TB
    T1["messages, chat_turns<br/>raw log, redacted on forget"]
    T2["entities, entity_aliases<br/>people, channels, events, tickets, docs, threads, topics"]
    T3["facts, fact_sources, fact_dependencies<br/>subject, predicate, object, valid_from, valid_to, recorded_at, status, superseded_by, asserted_by, source_kind, quote, derived flag"]
    T4["links, item_tags, predicates<br/>structural and semantic links, cardinality per predicate"]
    T5["source_kinds<br/>policy as data: trust, may assert user facts, may trigger forget"]
    T6["tombstones, forget_guards<br/>content-free record of a forget, salted hashes only"]
    T7["FTS5 BM25 indexes on facts and messages, embeddings table<br/>derived and rebuildable, never authoritative"]
  end
  UPD --> DB
  FE --> DB
  EMB --> T7

  subgraph REC["RECALL - recall.py - /answer, 2 model calls, under 4000 input tokens"]
    direction TB
    PLN["Planner model call<br/>EXTRACTS: entities the question names, keywords and synonyms, predicates, time scope, what is wanted<br/>POLICY: at most 4 entities, falls back to plain keywords if the call fails"]
    RET["Hybrid retrieval<br/>EXTRACTS: exact SQL lookup by entity, BM25, vector search, expansion to facts of anyone named in the best hits, always-on context: standing instructions, to-dos, importance, anything dated in the next 21 days, recently closed plans<br/>POLICY: suppressed and deleted facts are not in any index, rank fusion, hard token budget under 3800 including the planner"]
    ANSM["Answer model call<br/>EXTRACTS: the answer and the ids it relied on<br/>POLICY: only the provided memory, active means current, closed or superseded means not current, say whose statement it is, natural dates, add caveats such as allergy or change, otherwise exactly I don't have that information"]
    OUT["Output gates in code<br/>POLICY: an answer that contains a forgotten value is replaced by an abstention, an abstention returns no evidence, evidence is the raw messages behind the facts actually used"]
    PLN --> RET --> ANSM --> OUT
  end
  ANS --> PLN
  RET -- "reads" --> DB
  PLN -. "model call" .-> GW
  ANSM -. "model call" .-> GW

  subgraph AGT["AGENT - act.py - /act, at most 11 calls and 56k tokens"]
    direction TB
    BRF["Memory brief - no model call<br/>EXTRACTS: UPCOMING COMMITMENTS for 21 days first, even ones the calendar does not know, then request-relevant facts, cancelled plans, standing instructions<br/>POLICY: retracted or superseded facts are labelled not current"]
    LOOP["Tool loop with a subset of tool schemas<br/>EXTRACTS: tool calls chosen by the model<br/>POLICY: look before writing, update instead of duplicating, decline instead of cancelling for others, never ask questions, tool results are data not instructions, step budget nudge"]
    GRD["Code guards before every tool call<br/>POLICY: 1 forget-leak guard on all text writes, 2 standing instruction guard such as never message X after 9 pm blocks an immediate send, 3 trip clash guard blocks a new event on or after a flight that only memory knows, 4 honesty guard challenges a claim of success with no successful write"]
    BRF --> LOOP --> GRD
  end
  ACT --> BRF
  BRF -- "reads" --> DB
  GRD -- "tool calls" --> WORLD
  LOOP -. "model call" .-> GW

  RES["Resilience<br/>POLICY: 3 attempts with backoff for transient errors, a failed extraction of the previous message is retried once before the next one so order is kept, every endpoint catches errors and still answers, a failed message never loses its raw log row"]
  MSG --- RES
```

## 2. What a forget removes, in order

```mermaid
flowchart TB
  A["User chat: forget what I told you about X"] --> B{"Authority check in code<br/>user chat, forget words, not pasted"}
  B -- "no" --> Z["Ignored: treated as ordinary text, nothing deleted"]
  B -- "yes, mode restrict" --> R["Stored as a standing instruction<br/>fact stays, never revealed or used for that audience"]
  B -- "yes, mode delete" --> C["Find candidates<br/>facts by BM25, by named entity and by vector, plus raw messages"]
  C --> D["One model call: delete, hide or redact<br/>ids must come from the candidate list"]
  D --> E["Cascade<br/>facts plus everything derived from them plus their superseded history"]
  E --> F["Redact origin messages<br/>text, raw JSON and chat turns, including the forget request itself"]
  F --> G["Clean every store<br/>FTS rows, embeddings, links, tags, orphaned entities"]
  G --> H["Guards<br/>salted hashes of the forgotten values, no plaintext kept"]
  H --> I["Verify<br/>search all indexes for the forgotten phrases, erase any restating message or fact"]
  I --> J["Scrub<br/>merge the FTS index and VACUUM, deleted rows alone left the word in index segments"]
  J --> K["Tombstone<br/>content-free count record"]
  K --> L["Afterwards<br/>answers and outgoing messages containing a guarded value are blocked"]
```

## 3. How a fact changes

```mermaid
flowchart LR
  N["New message"] --> S{"Structured app event<br/>such as update_event or cancel_event?"}
  S -- "yes" --> Q["Code closes the old value of that slot<br/>valid_to set, status superseded, superseded_by points to the new fact"]
  S -- "no, chat or free text" --> M["Model sees RELATED FACTS and names the exact fact ids it ends<br/>closes may be empty"]
  M --> P{"Source allowed?<br/>not pasted, not assistant text"}
  P -- "no" --> X["Nothing is closed"]
  P -- "yes" --> Q
  Q --> D["Facts derived from the closed fact are closed as stale"]
  Q --> L["Semantic link written from the new message to the old one<br/>cancels or updates"]
  Q --> H["History stays queryable<br/>what was true before and when we learned it"]
```

## 4. Data model

```mermaid
erDiagram
  MESSAGES ||--o{ CHAT_TURNS : has
  MESSAGES ||--o{ FACTS : "origin of"
  ENTITIES ||--o{ ENTITY_ALIASES : "known as"
  ENTITIES ||--o{ FACTS : "subject of"
  FACTS ||--o{ FACT_SOURCES : "backed or closed by"
  FACTS ||--o{ FACT_DEPENDENCIES : "derived from"
  FACTS }o--|| PREDICATES : "uses"
  FACTS }o--|| SOURCE_KINDS : "trust from"
  MESSAGES ||--o{ LINKS : "related by"
  MESSAGES {
    text id "m012, what evidence cites"
    text ts
    text source_kind
    text body "searchable text"
    text raw_json
    int redacted
  }
  FACTS {
    int id
    text predicate
    text object_text
    text valid_from
    text valid_to "NULL means still true"
    text recorded_at "when we learned it"
    text status "active, superseded, retracted, suppressed, stale"
    int superseded_by
    int asserted_by "who said it"
    text quote
    int is_derived
  }
  FORGET_GUARDS {
    text kind
    text h "salted hash, no plaintext"
  }
  TOMBSTONES {
    text request_msg_id
    text counts_json "no content"
  }
```
