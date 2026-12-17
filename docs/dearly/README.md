# Dearly — working docs for humans and agents

**Dearly** is the product name; **Reflexion** is the codebase name. They are the same system. Do not rename
packages, bundle ids or collections to "Dearly" unless a decision in `decisions.md` says so.

Read these in order before you change anything:

| File | What it answers |
|---|---|
| [`discovery-2026-12.md`](discovery-2026-12.md) | What works today (with evidence), what is fragile, what to keep, the risk register |
| [`staging-architecture-and-milestones.md`](staging-architecture-and-milestones.md) | The target architecture for staging, milestones M0–M6 with acceptance criteria |
| [`agent-workflow-and-verification.md`](agent-workflow-and-verification.md) | How agents pick up, build, verify and hand over work; the automated verification plan |
| [`decisions.md`](decisions.md) | Decisions that need the product owner, and decisions already taken. Check this before acting |

## Ground rules that override convenience

1. **Not diagnostic, not emergency monitoring.** Caregivers see one of four reassurance states plus warm
   plain-language text. Cognitive-domain tags, scores and research baselines stay server-side.
2. **No real patient data** in development, tests, fixtures, prompts, screenshots or agent context.
   Staging uses synthetic personas only.
3. **Production is off-limits** to agents: no deploys, no `.env` edits, no DB writes, no `provision:device`
   against production, without written approval from the product owner in the project thread.
4. **Nothing merges to `main`** without the product owner's approval. Agents work on branches and open PRs.
5. **One-way data flow.** Mirror sends raw signals → server computes status → caregiver app renders it. Never
   compute status on a client.

## Environment facts that bite (verified 2026-12-17)

- Server needs Node 24 (`/opt/node24/bin` exists on cloud containers; the default `node` may be 22).
- `mongodb-memory-server` downloads from `fastdl.mongodb.org`, which the cloud sandbox proxy blocks. Work-around
  used in discovery: install `mongodb=7.0` from conda-forge with micromamba and set
  `MONGOMS_SYSTEM_BINARY=/path/to/mongod MONGOMS_VERSION=<that version>`. See the verification doc.
- `mirror-app` has no `tsx` dev dependency, so its `src/orchestration/*.test.ts` suites need
  `--import <some tsx>`; there is no npm script for them.
- `CLAUDE.md` is partly stale: there **is** CI (`.github/workflows/server.yml`, server only), and
  `caregiver-app` **does** have `typecheck` and `test` scripts and is already migrated almost entirely off the
  legacy API.
