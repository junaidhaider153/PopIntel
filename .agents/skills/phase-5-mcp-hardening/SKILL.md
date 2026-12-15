---
name: phase-5-mcp-hardening
description: "Phase 5 of PopIntel: FastMCP server (7 tools, 2 resources; stdio and mounted at /mcp), API and MCP integration tests, UI polish, latency, security and coverage. Use for tickets T6.1 to T6.4."
---
# /phase-5-mcp-hardening — MCP & Hardening (tickets T6.1–T6.4, 10–14 h)

Read: `docs/API_DOCUMENTATION.md`, `docs/TDD.md` (§3.0, §3.6–§3.7), `docs/UI_SPEC.md`, `.agents/rules/ai-agent-grounding.md` (rule 5).

1. `mcp/server.py` (T6.1): purpose-built tools over the **same service functions**; `mcp.http_app(path="/")` mounted at `/mcp` with `combine_lifespans`; also `popintel mcp` over stdio. Verified API: `Client(mcp)` in-memory lists tools.
2. Integration tests (T6.2): `httpx.AsyncClient` ASGI for REST and FastMCP in-memory client; payload parity between REST and MCP.
3. UI polish (T6.3): all 7 screens against the `docs/UI_SPEC.md` checklist; provenance badges everywhere.
4. Hardening (T6.4): API p95 < 200 ms, parameterised SQL and bounds tests, bind 127.0.0.1, no auth claims, `make cov` >= 80% on domain packages.

Exit gate: `make gate` + `make test` green; Claude Desktop (or another MCP client) calls a PopIntel tool.
