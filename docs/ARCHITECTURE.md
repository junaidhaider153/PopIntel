# System Architecture — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14

All diagrams use Mermaid (rendered natively on GitHub, VS Code, and Google Antigravity). Module-level interfaces live in `docs/TDD.md`; mathematical contracts live in `docs/TRD.md`.

---

## 1. System Context Diagram

```mermaid
flowchart LR
    subgraph ExternalSources["Authoritative Upstream Sources"]
        WPP[(UN WPP 2024<br/>Bulk CSV + rev.1)]
        WB[(World Bank WDI<br/>Indicators API v2)]
        IHME[(IHME GBD 2021 / WCDE<br/>v0.2.0 Optional)]
        PDFs[(UN Methodology &<br/>Demographic PDFs)]
    end

    subgraph PopIntelCore["PopIntel Core Engine (src/popintel/)"]
        ING[Ingestion Adapters +<br/>Pandera Contracts]
        DB[(DuckDB + Parquet<br/>Relational + FTS + Vectors)]
        SIM[Leslie Cohort Simulator &<br/>Momentum Engine]
        ML[Embargoed ML + MAPIE +<br/>Grouped SHAP + Twins]
        AGENT[PydanticAI Orchestrator +<br/>Numeric Claim Auditor]
    end

    subgraph Interfaces["Thin Transport & UI Layer"]
        API[FastAPI REST /v1/*]
        MCP[FastMCP Server<br/>/mcp & stdio]
        CLI[Typer CLI]
        UI[Streamlit + Plotly<br/>API-Only Dashboard]
    end

    subgraph Consumers["Users & AI Clients"]
        HUMAN[Analysts / Researchers]
        AICLI[Claude Desktop / Cursor /<br/>Gemini CLI]
    end

    WPP & WB & IHME --> ING --> DB
    PDFs --> ING
    DB --> SIM & ML & AGENT
    SIM & ML --> SVC
    SVC[Shared Service Layer<br/>services/ + models.py] --> AGENT
    SVC --> API & MCP & CLI
    API --> UI --> HUMAN
    MCP --> AICLI
```

---

## 2. Temporal Cutoff & 5-Year Embargo Timeline (Zero Leakage)

```mermaid
gantt
    title Embargoed Rolling-Origin ML Protocol (Horizon h=5, Hard Cutoff = 2023)
    dateFormat YYYY
    axisFormat %Y

    section Data Regime
    Observed & Estimated Ground Truth (UN WPP <= 2023) :active, 1950, 2023
    UN Projections (SEALED OUT of ML Training/Eval)    :crit, 2024, 2040

    section Fold 1 (Eval 2008 -> 2013)
    Fit origins <= 1994                                :done, 1960, 1994
    Calibration origins 1999..2003 (MAPIE conformalize) :active, 1999, 2003
    Outer embargo (2004..2007)                         :milestone, 2004, 4y
    Eval Target Window (2008 -> 2013)                  :active, 2008, 5y

    section Fold 2 (Eval 2013 -> 2018)
    Fit origins <= 1999                                :done, 1960, 1999
    Calibration origins 2004..2008                     :active, 2004, 2008
    Outer embargo (2009..2012)                         :milestone, 2009, 4y
    Eval Target Window (2013 -> 2018)                  :active, 2013, 5y

    section Fold 3 Holdout (Eval 2018 -> 2023)
    Fit origins <= 2004                                :done, 1960, 2004
    Calibration origins 2009..2013                     :active, 2009, 2013
    Outer embargo (2014..2017)                         :milestone, 2014, 4y
    Final Holdout Window (2018 -> 2023)                :crit, 2018, 5y
```

---

## 3. Evidence-Grounded AI Q&A & Numeric Claim Audit Sequence

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI / FastMCP
    participant Orch as PydanticAI Orchestrator
    participant Tools as Deterministic Tools (DuckDB/Leslie/ML)
    participant RAG as DuckDB Hybrid RAG (BM25+FastEmbed RRF)
    participant Audit as Numeric Claim Auditor

    User->>API: "Why is Pakistan growing faster than Japan, and what if TFR hits 2.1?"
    API->>Orch: run(question)
    Orch->>Tools: compare_countries(["PAK", "JPN"], 2000, 2023)
    Tools-->>Orch: Verified JSON + ToolEvidenceLedger
    Orch->>Tools: run_cohort_simulation("PAK", tfr_target=2.1, horizon=30)
    Tools-->>Orch: Verified Projection + Momentum Decomposition
    Orch->>RAG: search_methodology("demographic momentum replacement fertility")
    RAG-->>Orch: Top-5 Cited UN WPP Methodology Chunks
    Orch->>Audit: GroundedAnswer draft (key_figures + evidence_ref) + ToolEvidenceLedger
    Audit->>Audit: Stage A bind figures to ledger; Stage B match prose numbers at printed precision; scan causal phrases
    alt All claims verified
        Audit-->>API: GroundedAnswer (audit_status="verified")
    else Unverified number detected
        Audit->>Orch: 1 targeted repair pass with exact numeric diff
        Orch->>Audit: Repaired draft
        alt Still unverified
            Audit-->>API: Fail-closed GroundedAnswer (audit_status="abstained" + raw verified table)
        end
    end
    API-->>User: Audited Answer + Citations + Observation Type Badges
```

---

## 4. Dual FastAPI + FastMCP Service Architecture

```mermaid
flowchart TB
    subgraph SingleProcess["Single ASGI Process (popintel serve)"]
        LIFE[Combined Lifespan Manager<br/>Read-Only DuckDB Pool + Verified Model Bundle]
        SVC[Shared Domain Service Layer<br/>analytics / simulation / ml / agent]
        REST[FastAPI Router /v1/*<br/>OpenAPI + Provenance Envelopes]
        MCPHTTP[FastMCP ASGI App /mcp<br/>Streamable HTTP Transport]
        LIFE --> SVC
        SVC --> REST
        SVC --> MCPHTTP
    end

    CLI_MCP[popintel mcp<br/>stdio Transport] --> SVC
    ST[Streamlit Dashboard] -->|HTTP / httpx| REST
    AGENTS[Claude Desktop / Cursor / Gemini CLI] -->|MCP Protocol| MCPHTTP
    AGENTS -->|Local stdio| CLI_MCP
```
