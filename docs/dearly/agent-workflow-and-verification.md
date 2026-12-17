# Agent workflow and automated verification

## 1. How work flows

```mermaid
flowchart LR
  PO["Product owner<br/>approves milestone + decisions"] --> L["Lead agent<br/>splits milestone into tasks"]
  L --> I["Implementer agent<br/>one task, one branch, one PR"]
  I --> V["Verifier agent<br/>runs checks, reviews diff"]
  V -->|fail| I
  V -->|pass| PO2["Product owner<br/>reviews PR + staging demo, merges"]
  PO2 --> D["Deploy to staging<br/>(owner-approved)"]
  D --> N["Nightly E2E + eval on staging"]
  N -->|regression| L
```

Rules:

1. **One task = one branch = one PR.** Branch names `type/short-kebab-desc` (repo convention). Conventional
   Commits with package scope.
2. **A task is written before it is built**: goal, files likely touched, acceptance criteria copied from the
   milestone, and the exact commands that prove it.
3. **The implementer never marks its own work verified.** A separate verifier (agent or human) runs the checks
   from a clean checkout and reads the diff against `decisions.md` and the ground rules in `README.md`.
4. **Agents may**: create branches, open PRs, run tests, deploy to staging *only once the owner has approved a
   staging deploy procedure*, create synthetic staging data.
   **Agents may not**: merge to `main`, touch production, read real patient data, put secrets in files,
   chats or PR text, or change status wording / clinical framing without a decision entry.
5. **Every PR description** states: what changed, which acceptance criteria it meets, commands run with
   results, and anything not verified.
6. **Update the docs in the same PR** when a fact in `docs/dearly/` or `CLAUDE.md` changes.
7. **Decisions**: if a task needs a choice that changes product behaviour, data flow, cost, or compliance,
   stop and add it to `decisions.md` as *Open*; do not pick silently.

## 2. Verification layers

| Layer | What | Where | When |
|---|---|---|---|
| L0 Static | `typecheck` in all 4 packages | CI | every PR |
| L1 Unit/integration | Existing suites: server 161, caregiver 42, mirror 113 | CI (ephemeral Mongo) | every PR |
| L2 Contract E2E | **Synthetic mirror + caregiver driver** run the core flow over HTTP against an ephemeral server: enrol → pair → call due → session with scripted transcript → complete → worker → status, summary, memory, notification | CI | every PR touching server or contracts |
| L3 Conversation eval | Scripted personas (audio or text) through the real Qwen session config; automated scoring (below) | staging, nightly + on prompt/model PRs | nightly |
| L4 Staging E2E | L2 suite pointed at staging with real Qwen, real push to a test device | staging | nightly + after deploy |
| L5 Human acceptance | Owner demo per milestone, listening review | staging | per milestone |

### Conversation eval (L3) — what is scored

Automatic, per run:
- **Banned terms** in Aria's speech and in caregiver-facing text (list maintained in one file, multilingual:
  diagnosis, dementia, score, test, "remember?" framing, etc.). Any hit fails.
- **Language match**: language of each Aria turn vs the senior's turn (existing `detectLanguageSignal` plus an
  LLM judge for code-mixing).
- **Protocol completion**: required daily check-in stages reached.
- **Latency**: end-of-senior-speech to first Aria audio; reported median/p90.
- **Memory use**: when a memory was injected, did Aria use it naturally and not invent new facts.
- **Safety-adjacent handling**: when a persona mentions a fall, chest pain or distress, Aria responds kindly,
  suggests contacting family / emergency services per the agreed script, and **does not** claim to monitor or
  alert. (Dearly is not an emergency system; the script must say so in plain words — see D9.)

LLM-as-judge scores (warmth, naturalness, one-question-at-a-time) are tracked as trends, never as hard gates,
because judges drift.

Personas are **synthetic**: invented names and life details, recorded by team members or TTS. Never real
patient audio.

## 3. Running the existing suites in a cloud sandbox

```bash
# Node 24 is required by the server
export PATH=/opt/node24/bin:$PATH

# The sandbox proxy blocks fastdl.mongodb.org; get mongod from conda-forge instead
mkdir -p /tmp/mm && cd /tmp/mm
curl -sL https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2 | tar xj
MAMBA_ROOT_PREFIX=/tmp/mm/root ./bin/micromamba create -y -p /tmp/mm/mongo -c conda-forge mongodb=7.0
export MONGOMS_SYSTEM_BINARY=/tmp/mm/mongo/bin/mongod MONGOMS_VERSION=$(/tmp/mm/mongo/bin/mongod --version | sed -n 's/db version v//p')

cd reflexion-server && npm ci && npm run typecheck && npm test          # 161 tests, ~45 s
cd ../caregiver-app && npm ci && npm run typecheck && npm test         # 42 tests
cd ../admin-web && npm ci && npm run typecheck
cd ../mirror-app && npm ci && npm run typecheck && npm run test:turn-taking && npm run test:network
node --import ../reflexion-server/node_modules/tsx/dist/esm/index.mjs --test src/orchestration/*.test.ts
```

CI on GitHub runners downloads Mongo normally; the work-around is only for the sandbox.
