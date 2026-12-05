# 08: MCP Transports, Progress/Logging, Sampling, Stateless HTTP and Load Balancers

A common Agentic AI interview scenario, and an area where candidates often give factually wrong answers (for example "sampling = testing random samples"). Learn it in this order: **architecture → messages → transports → server-initiated features → stateless/load balancer**. Once you get the "who can send messages to whom" idea, every question in this area follows from it.

---

## 1. MCP architecture in 60 seconds

**MCP (Model Context Protocol)** is an open protocol that lets an AI application connect to external tools and data in a standard way. Think "USB-C for AI tools".

```
┌──────────────── HOST (Claude Desktop, IDE, your agent app) ─────────────┐
│   LLM  ◄──►  MCP CLIENT #1  ◄──── transport ────►  MCP SERVER A (files) │
│              MCP CLIENT #2  ◄──── transport ────►  MCP SERVER B (DB)    │
└─────────────────────────────────────────────────────────────────────────┘
```
- **Host:** the app the user uses; it owns the LLM and the user's trust/consent.
- **Client:** lives inside the host; one client per server connection (1:1).
- **Server:** exposes capabilities. It **does not own an LLM**.

Everything is **JSON-RPC 2.0** messages: **requests** (with an id, expect a response), **responses**, and **notifications** (no id, no response).

### What servers provide (server → client capabilities)
| Primitive | Controlled by | Example |
|---|---|---|
| **Tools** | Model (the LLM decides to call them) | `query_db`, `send_email` |
| **Resources** | Application (data to read) | file contents, DB schema |
| **Prompts** | User (templates) | `/summarize` slash command |

### What clients provide (client → server capabilities): the part most people miss
| Feature | What it does |
|---|---|
| **Sampling** | The server asks the **client's LLM** to generate a completion |
| **Elicitation** | The server asks the **user** for input mid-task |
| **Roots** | Which folders/URIs the server may operate on |

### Utilities (server-initiated notifications)
- **Progress:** `notifications/progress` with a `progressToken` (current/total). This is what drives the progress bar.
- **Logging:** `notifications/message` with a level (debug/info/warning/error). These are the log messages.

**Key insight:** tool calls are **client → server** request/response. Progress, logging and sampling are **server → client** messages. Server → client messages need a channel open *back to that specific client*. Remember this; the rest follows from it.

---

## 2. The two transports

### stdio
- The **client launches the server as a local subprocess** and they exchange JSON-RPC over **stdin/stdout** (logs to stderr).
- The connection is **persistent and fully bidirectional** for the life of the process, so the server can send progress, logs and sampling requests at any time.
- **Exactly one client** per server process. Local machine only. No network, no auth needed (inherits the OS user's permissions).
- Use for: Claude Desktop / IDE integrations, local file/git tools, developer tools, anything touching local resources, single-user.

### Streamable HTTP (current standard; replaced the older HTTP+SSE transport)
- The server is an independent web service with **one MCP endpoint** (e.g. `/mcp`).
- The client sends each JSON-RPC message as an **HTTP POST**.
- The server replies either with **a single JSON response** or by **opening an SSE stream** (`text/event-stream`) on that POST's response. It can send progress/logs/requests on that stream before the final result.
- The client can also **GET** the endpoint to open a standalone SSE stream for server-initiated messages that aren't tied to a request.
- **Sessions:** the server issues an `Mcp-Session-Id` header at initialisation, and the client sends it on every later request. **Resumability:** SSE event ids + `Last-Event-ID` to resume after a disconnect.
- Many clients, remote, auth (OAuth 2.1), horizontally scalable.
- Use for: shared/team servers, SaaS integrations, cloud-hosted tools, multi-tenant.

| | stdio | Streamable HTTP |
|---|---|---|
| Where | Same machine, subprocess | Network, remote |
| Clients | 1 | Many |
| Bidirectional | Always (persistent pipes) | Via SSE streams + session |
| Auth | OS process | OAuth / tokens / headers |
| Scaling | None | Load balancer, replicas |
| Latency | Lowest | Network |
| Ops concerns | None | Sessions, proxies, timeouts |

Common weak answer: *"stdio for single chat, streamable HTTP for continuous connection"*. That is backwards. **stdio is the *more* continuous connection.** The difference is **local subprocess vs remote network service**, not "single chat vs streaming".

---

## 3. Sampling (the most important correction)

**Sampling = the MCP server asks the client (host) to run an LLM completion on its behalf.** The method is `sampling/createMessage`.

```
User → Host LLM → calls tool "summarize_report" on Server
                        Server fetches data (10k rows)
                        Server ──sampling/createMessage("Summarise this…")──► Client
                        Client: (optionally shows the user for approval)
                        Client runs the HOST's LLM ──► completion
                        Server ◄── result ──
                        Server returns the summary as the tool result
```

**Why a server uses sampling instead of its own API key:**
1. **No credentials in the server.** It doesn't need to store or manage an OpenAI/Anthropic key (fewer secrets, less leakage risk).
2. **Cost is on the user/host side**, not the server author's. A public server can't be abused to rack up the author's bill.
3. **Model choice stays with the user/host.** The server sends *model preferences* (hints, cost/speed/intelligence priorities); the client picks the actual model.
4. **Human in the loop / safety:** the client can show and edit the prompt and the completion before they go back to the server, so the host controls what the LLM sees.
5. **Model-agnostic servers:** the same server works with Claude, GPT, local models, etc.

Trade-offs: it depends on the client supporting the sampling capability (many don't); there is an extra round trip; and the server can't guarantee which model it gets.

Common weak answer: *"sampling is testing random samples to validate the server"*. That is the statistics meaning of the word, not the MCP meaning. *"MCP server acts as a client to the internet"* is just an outbound HTTP call, not sampling.

---

## 4. Why progress bars and logs vanish and summarisation silently stops behind a load balancer

The scenario: it works locally (stdio); remotely behind a load balancer, the progress bar and logs disappear and summarisation (sampling) silently stops.

### Root cause: server → client messages lost their path back
Locally over stdio there is one persistent pipe, so every notification and sampling request reaches the client.
Remotely, the deployment is usually one of these:

1. **Stateless HTTP mode** was enabled to work with the load balancer (e.g. FastMCP `stateless_http=True`, often with `json_response=True`):
   - No session, so the server has **no channel to push messages back** outside the immediate response.
   - With JSON responses (not SSE), the response is **one JSON object at the end**, so intermediate progress/log notifications have nowhere to go and are **dropped**.
   - **Sampling** is a *server-initiated request that needs the client's reply*. The client's reply arrives as a **new POST**, which may hit **a different replica** that knows nothing about the waiting tool call. Or the server simply has no session to send it on. So it fails, and if the code catches the error and falls back, it **fails silently**.
2. **Stateful mode but no sticky sessions:** request 1 goes to replica A (which holds the session and the open SSE stream); request 2 goes to replica B, which returns "unknown session" or has no stream. Notifications are emitted on A but the client is listening via B.
3. **Proxy / load balancer behaviour that breaks SSE:**
   - **Response buffering** (e.g. nginx `proxy_buffering on`) holds the stream until it completes, so progress arrives all at once at the end or never.
   - **Idle timeouts** (e.g. AWS ALB default 60 s) kill long-lived SSE streams.
   - HTTP/1.1 vs HTTP/2 handling, or compression middleware buffering the stream.
4. **The client didn't declare the sampling capability** for the remote connection, so the server skips summarisation.

### Why stateless HTTP breaks sampling and progress/logging but NOT tool execution
> **Tool execution is a self-contained client → server request/response.** The client POSTs `tools/call`, any replica can handle it, and the result returns in the same HTTP response. No memory between requests is needed, so it works in stateless mode.
>
> **Progress and logging are server → client notifications sent *during* the request,** and **sampling is a server → client *request* that waits for the client's reply.** Both need a persistent, session-bound channel back to *that* client, and sampling also needs the server to remember the pending tool call until the reply arrives. Stateless mode removes sessions and server-side state, and a load balancer spreads the messages across replicas, so these features break while plain tool calls still work.

### Fixes (production answer)
- Keep **stateful** Streamable HTTP and use **sticky sessions** keyed on the `Mcp-Session-Id` header (or consistent hashing) at the load balancer.
- Or share session state across replicas: an **external session store + message bus** (e.g. Redis pub/sub) so any replica can route a message to the replica holding the client's stream.
- **Use SSE responses** (not `json_response=True`) when you need progress/logs.
- Proxy settings: **disable buffering** for `text/event-stream` (`X-Accel-Buffering: no`), **raise idle timeouts**, send **keep-alive / heartbeat** events, support **resumability** (`Last-Event-ID`).
- Check the **client capabilities** at initialisation; if sampling isn't supported, **fail loudly** (return an error or a non-summarised result with a warning) rather than silently.
- If true statelessness is required, **move the work**: make summarisation a separate tool the host's LLM calls itself, or have the server call an LLM with its own key (accepting the cost and credential trade-off).

---

## 5. When to choose stdio over Streamable HTTP

**Choose stdio when:**
- The server runs on the **same machine** as the host (Claude Desktop, VS Code, Cursor).
- It needs **local resources**: the file system, a local git repo, local DBs, the CLI.
- It is **single user**, and you want zero network exposure, no auth to build, and the lowest latency.
- Example: a filesystem server, a git server, a local SQLite explorer.

**Choose Streamable HTTP when:**
- **Many users or agents** share one server, it's **hosted remotely** (cloud, Lambda, k8s), or offered as a SaaS integration.
- You need **centralised auth, auditing, rate limiting, or scaling**.
- Example: a company Jira/Salesforce MCP server used by the whole team, or a remote "deep research" server with long-running tools.

---

## 6. Model 2-minute answer for Q2

> "MCP has two transports. stdio runs the server as a local subprocess with JSON-RPC over stdin and stdout: one client, and a persistent bidirectional pipe. Streamable HTTP runs it as a remote service: the client POSTs each message, and the server answers with JSON or an SSE stream, using an Mcp-Session-Id to tie requests together.
>
> The key distinction is the direction of messages. Tool calls are client-to-server request/response. But progress notifications, log messages and sampling are server-to-client: sampling is the server asking the client's LLM to generate a completion, which is how the summarisation feature works without the server holding its own API key or paying for tokens.
>
> Locally over stdio, there's always a pipe back to the client, so everything works. Behind a load balancer, especially in stateless HTTP mode, there's no session, and with JSON responses the progress and log notifications have nowhere to go, so they vanish. Sampling needs the client's reply to reach the same replica that's waiting for it, but the load balancer may send it elsewhere. So summarisation fails, and if the code swallows the error, it fails silently. Tool calls keep working because each one is self-contained.
>
> To fix it, I'd keep stateful mode with sticky sessions on Mcp-Session-Id, or a shared session store with Redis pub/sub across replicas; use SSE responses; disable proxy buffering and raise idle timeouts; check the client's sampling capability at initialisation and fail loudly if it's missing. I'd pick stdio for local single-user tools like file or git access, and Streamable HTTP for shared, remote, multi-tenant servers."

---

## 7. Weak answers vs strong answers

| Asked | Weak answer | Correct |
|---|---|---|
| Why logs/progress vanish | "should be hosted as a server… endpoints accessible…" | Server → client notifications lose their channel (stateless / no sticky session / proxy buffering) |
| stdio vs HTTP | "stdio = one-time output; HTTP for streaming" | stdio = local persistent bidirectional pipe; HTTP = remote, many clients, SSE + sessions |
| Sampling | "testing random samples to validate the server" | Server asks the client's LLM for a completion (`sampling/createMessage`) |
| Why sampling vs own key | "don't share credentials…" | No key in the server, host pays, host picks the model, human approval |
| When stdio | "single chat session… HTTP preferable" (self-contradicting) | Local, single-user, local resources, no network |
| Stateless breaks sampling but not tools | "stateless will break things and tools… yes" | See the boxed answer in section 4 |

**Code:** `code/mcp_progress_sampling_server.py` shows a FastMCP server with progress, logging and sampling, and the stateless flag that breaks them.
