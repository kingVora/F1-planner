# PLAN.md — Turning F1-planner into a Claude Code plugin

> Working plan for Claude Code. Read this file fully before touching code.
> Work phase by phase, stop at each **Checkpoint**, and wait for Vora's go-ahead.

## 0. Why we're doing this, and what changes

The current project is a CrewAI crew of 6 GPT-4o agents. Inside Claude Code, **Claude is the orchestrator**, so CrewAI and the OpenAI dependency are redundant in the plugin. What's worth keeping:

| Keep (this is the real value) | Drop / replace |
|---|---|
| Domain rules in `config/tasks.yaml`: Trackside → Hub → Value tier trial, 70% fixed-cost rule, daily allowance, CRITICAL/BUDGET/COMFORTABLE/LUXURY classification, "never downgrade the ticket", "never fabricate costs" | CrewAI, agents.yaml personas, OpenAI key, GPT-4o cost tracking (`usage_metrics.py`) |
| SerpApi flight + hotel wrappers, retry (tenacity), disk cache (diskcache) | Serper (Claude has built-in web search) |
| Pydantic `TripInput` validation | Output post-processing that strips `Thought:`/`Action:` leaks (a CrewAI-only problem) |

**Core design principle:** the LLM shouldn't do arithmetic or invent data. Anything deterministic (budget math, tier selection, classification, date windows) becomes a **tested Python tool**. The skill handles judgment and writing (which grandstand, how the itinerary flows).

**Positioning:** nobody has an F1 trip-planning plugin yet, but there are already plenty of F1 data MCPs (e.g. Pitwall) and generic SerpApi travel MCPs (e.g. cosmo-travel-mcp). We differentiate on the *race-weekend-aware planning logic*, not on raw data access.

## 1. Target layout

```
F1-planner/                      # repo root = marketplace root
├── .claude-plugin/
│   └── marketplace.json         # lets users: /plugin marketplace add kingVora/F1-planner
├── plugins/gp-trip-planner/     # the plugin itself
│   ├── .claude-plugin/plugin.json
│   ├── .mcp.json                # stdio server: uv run --project ${CLAUDE_PLUGIN_ROOT} ...
│   ├── skills/
│   │   └── plan-gp-trip/
│   │       ├── SKILL.md         # the workflow (see Phase 3)
│   │       └── references/
│   │           ├── budget-rules.md
│   │           └── briefing-template.md
│   ├── server/                  # Python MCP server (official `mcp` SDK, FastMCP)
│   │   ├── pyproject.toml / uv.lock
│   │   └── gp_trip/
│   │       ├── server.py        # tool registrations only
│   │       ├── calendar.py      # race weekend + sessions
│   │       ├── circuits.json    # curated: circuit → city, lat/lon, nearest IATA airports, transit notes
│   │       ├── travel.py        # flights, hotels (ported from tools/tools.py)
│   │       ├── fx.py            # open.er-api.com
│   │       ├── budget.py        # deterministic budget engine
│   │       └── cache.py
│   │   └── tests/
│   └── evals/                   # plugin eval cases (Phase 5)
├── legacy/crewai/               # the original crew, kept intact and runnable (or tag it, see Phase 1)
└── README.md
```

**Naming:** the plugin name must not start with `claude-` (the validator reserves it). Avoid "F1"/"Formula 1" in the plugin *name* because of trademark issues if we ever submit to Anthropic's directory. Use `gp-trip-planner`, with display name "Grand Prix Trip Planner". The repo name can stay.

## 2. Phases

### Phase 1: Preserve and clean up (small)
- [ ] Tag current `main` as `v0-crewai` so the original stays reachable.
- [ ] Move CrewAI code to `legacy/crewai/` (or delete it after tagging; ask Vora).
- [ ] Fix the bug: `tasks.yaml` hardcodes "SIN → HYD" in the flight report note; make it use `{source_city}`/`{destination_city}`.
- [ ] Remove the unmeasured "~90% SerpApi spend reduction" claim from the README. Either delete it or replace it with a real measurement (cache hit rate from logs across N dev runs).

**Checkpoint 1:** show the diff.

### Phase 2: Deterministic core + MCP server
Port and harden. Every tool returns **structured JSON** (Pydantic models), not prose.

| Tool | Input → Output | Notes |
|---|---|---|
| `get_race_weekend(grand_prix, year?)` | → weekend dates, all session start times (local + UTC), always-provisional times_note (circuit, city and country come from `get_circuit_info`) | Source: OpenF1 (`/meetings`, `/sessions`, free, no key) or FastF1 schedule. **Verify first:** does either one publish *next season's* calendar early enough? If not, fall back to a curated JSON + web-search confirmation. |
| `get_circuit_info(grand_prix)` | → nearest airports (IATA), circuit lat/lon, timezone, hotel search areas per tier, typical transit to circuit | From `circuits.json`, curated by hand. This is our original data asset; no one else has it bundled. Holds only facts that stay true for years; anything per-season (dates, sessions, grandstands, prices) is fetched live. |
| `search_flights(origin_iata, dest_iata, out_date, ret_date, currency)` | → top options + booking URL | Port from `tools.py`. Keep retry + 6h cache. |
| `search_hotels(query, check_in, check_out, currency, sort_by)` | → list with nightly/total rate, link, lat/lon | Port. **Add a distance-to-circuit field** using circuit lat/lon (enables a real "commute" ranking). |
| `get_fx_rate(from, to)` | → rate + timestamp | Port. |
| `plan_budget(total, currency, days, flight_cost, ticket_cost, tiers[])` | → chosen tier, per-tier trial table, daily allowance, classification, contingency | **New, pure Python, 100% unit-tested.** Encodes the 70% rule and tier trial from tasks.yaml. |
| `suggest_trip_window(first_day, last_day, days)` | → fly-out/return dates centred on the race weekend, nights, and a note warning about tight dates and overnight flights | Pure function, tested. |
| `get_race_weekend_weather(grand_prix)` | → air/track temperature range, humidity, rain during last year's race weekend(s) at that circuit | OpenF1 `/weather?meeting_key=…` (free, no key), matched via `circuit_key`. Past weekends only, so it's "what it was like last time", not a forecast. Summarize in Python (min/max/avg, share of samples with rain); never return the raw minute-by-minute rows. Looks back up to 3 seasons for the newest finished race with readings; returns a whole-weekend and a Race-only summary. If none exists, the result says so and the skill web-searches the typical weather for the race month, labelled a general estimate. Zero track temperatures (sensor dropouts) are dropped. Built after `circuits.json`. |

Secrets: SerpApi key is declared in `plugin.json` as `userConfig.serpapi_api_key` with `"sensitive": true`, passed to the server via `.mcp.json` `env: { "SERPAPI_API_KEY": "${user_config.serpapi_api_key}" }`. Tools that need it must fail with a clear message ("set your SerpApi key in /config") instead of crashing. Calendar/circuit/fx/budget tools work **without** any key.

Server launch (in `.mcp.json`): `uv run --locked --project ${CLAUDE_PLUGIN_ROOT}/server python -m gp_trip.server`. Cache dir → `${CLAUDE_PLUGIN_DATA}` (persists across updates; never write to `CLAUDE_PLUGIN_ROOT`).

Tests (pytest): budget engine edge cases (no tier fits → Value + CRITICAL; exact 70% boundary; currency mismatch), trip window math, and travel tools against **recorded SerpApi fixtures** (no live calls in CI).

**Checkpoint 2:** `pytest` green; server starts and lists tools via the MCP inspector or `claude --plugin-dir`.

### Phase 3: Skill (the workflow layer)
`skills/plan-gp-trip/SKILL.md`, which triggers on things like "plan a trip to the Singapore GP", "budget for Monza 2027".

Workflow it must enforce:
1. Collect inputs (origin city, GP, year, days, budget + currency). Ask only for what's missing.
2. `get_race_weekend` → `suggest_trip_window`.
3. `get_circuit_info` → `search_flights`.
4. Three `search_hotels` calls (Trackside / Hub / Value), checking the descending-price order. Prefer hotels by distance-to-circuit from the tool, not vibes.
5. Tickets: web search the official ticket page (organiser or F1) for the grandstand list, prices and availability **with source links**; `get_fx_rate` to convert; pass the chosen price to `plan_budget` as `ticket_cost`. Grandstands are not stored in `circuits.json`; they change every season. Mark prices as unverified if no official source is found. (This is the weakest data; be honest in the output.)
6. `plan_budget`: **never compute the budget in prose**.
7. Itinerary: built around the session times from step 2; free days get the city.
8. Write the briefing using `references/briefing-template.md`. Every number traces to a tool result or a cited source; missing data is stated, never filled in.
9. Interop: if the user already has another flights/hotels MCP installed, the skill may use it. Our tools are the fallback, not a requirement.

Keep SKILL.md short; push detail into `references/`.

**Checkpoint 3:** a real end-to-end run in Claude Code (`claude --plugin-dir plugins/gp-trip-planner`), output reviewed by Vora.

### Phase 4: Packaging + distribution
- [ ] `plugin.json`: name, displayName, version `0.1.0`, description, author, repository, license (MIT), keywords, userConfig.
- [ ] Root `.claude-plugin/marketplace.json` listing the plugin from `./plugins/gp-trip-planner`.
- [ ] `claude plugin validate plugins/gp-trip-planner --strict` passes.
- [ ] Install test from a clean machine/profile: `/plugin marketplace add kingVora/F1-planner` → `/plugin install gp-trip-planner@...`.
- [ ] README rewritten: what it does, 60-second install, key setup, what works without keys, honest limitations (ticket prices, SerpApi free tier ≈100 searches/month, about 5–6 per plan), disclaimer.

### Phase 5: Quality and proof
- [ ] Plugin evals in `evals/`: 4–6 cases (cheap budget → CRITICAL; luxury budget; street circuit vs permanent circuit; missing SerpApi key → graceful degradation; unknown GP name → asks or corrects).
- [ ] GitHub Actions: pytest + `claude plugin validate --strict`.
- [ ] Measure something real (avg SerpApi calls per plan, cache hit rate on rerun) and put *that* in the README.

### Phase 6 (optional): Reach
- Generalize: `get_race_weekend` is one "event provider". Adding MotoGP, or a generic "event with sessions" provider, turns this from an F1 toy into an event-trip planner.
- List on community directories (claudemarketplaces.com etc.); consider Anthropic's directory once stable.
- Alternative contribution route: upstream an "event-aware itinerary" feature to an established travel MCP.

## 3. Ownership note (for Vora, the human)
The original code was largely AI-generated. For this version, **write `budget.py` and the `circuits.json` schema yourself** and let Claude review them. Those are the parts an interviewer will ask about. Let Claude scaffold the boilerplate (server wiring, packaging, CI).

## 4. Non-goals (for now)
No booking or payments. No hosted/remote server. No UI. No scraping of ticket sites.
