# Discovery report — December 2026

Read-only assessment of `tktonny/reflexion` at `a85d66d` (last commit 2026-08-12; no commits for four months).
No code, infrastructure or production data was touched. Every "works" claim below was checked by running
something or reading the code path named.

## 1. Headline

The system is **much further along than a prototype**, and a rewrite is not justified. The backend
(`reflexion-server`) is a carefully built, well-tested v1 API with real device identity, idempotency,
transactions, an outbox worker and a deterministic, non-diagnostic status engine. The caregiver app has
already been migrated almost entirely onto that v1 API.

What is missing for Dearly's stated core flow is mostly **product glue and operations**, not foundations:

- there is **no "senior receives a call"** — the mirror conversation starts only when the senior says the
  wake word or taps the screen;
- **memory** is a thin 8-fact list that only the device writes, with no provenance or caregiver control;
- there is **no staging environment**, so nothing has ever been verified end to end anywhere except
  production and individual laptops;
- **voice quality and multilingual behaviour have no automated measurement**;
- a **tokenless legacy API** is still in the server, scheduled for sunset in **two weeks (2026-12-31)**, and
  exposes patient data to anyone holding an id.

## 2. What works — evidence

| Area | Evidence (run on 2026-12-17) |
|---|---|
| Server typecheck | `npm run typecheck` passes |
| Server tests | **161/161 pass** on Node 24 + MongoDB 7.0 replica set (`npm test`, 42 s). Includes 18+ HTTP integration tests across auth, pairing, credential exchange, sessions, artifacts, outbox, monitoring, notifications, privacy, Care Circle |
| Server CI | `.github/workflows/server.yml` runs typecheck, full suite, `npm audit`, build on every server change. Last runs (Aug 2026) green |
| Caregiver app | `npm run typecheck` passes; **42/42** unit tests pass |
| Admin web | `npm run typecheck` passes |
| Mirror app | `npm run typecheck` passes; turn-taking **21/21**; Electron/network **82/82**; orchestration (daily check-in flow, telemetry) **10/10** |
| Device identity | Per-device bootstrap token → 6-digit pairing claimed by caregiver → one-time exchange ticket → rotating device credential. Re-checked against DB on every request (`v1/platform/auth.ts`) |
| No provider keys on devices | Mirror gets a short-lived DashScope token per session (`v1/platform/qwen.ts`, `POST /sessions/:id/realtime-tickets`) |
| Status engine | Pure function `evaluateReassuranceStatus` (`v1/monitoring/reassuranceStatus.ts`), versioned rules, 4 states, shadow-isolated research path |
| Daily conversation protocol | Deterministic 5-turn flow + conditional medication + twice-weekly reminiscence (`docs/mirror-app/daily-conversation-v2.md`, `mirror-app/src/orchestration/dailyCheckinFlow.ts`) |
| Caregiver updates | Completion / missed / streak / technical notifications materialised by worker and `finalizeDay` job, pushed via Expo push (`v1/notifications/push.ts`) |
| Privacy controls | Consent gates, consent withdrawal, selected deletion, retention jobs, audit events — all covered by integration tests |
| Multilingual plumbing | Language detection and voice selection for English, Mandarin, Minnan (Hokkien), Cantonese, Malay, Tamil, Hindi, Urdu (`mirror-app/src/orchestration/voice.ts`); prompts exist in **English and Chinese only** (`mirror-app/src/prompts/`) |

Not verified (no way to do so read-only, and no staging exists): a real conversation with Qwen, real push
delivery, the production deployment's actual env flags, hardware audio behaviour.

## 3. Incomplete, fragile, duplicated or unsound

Ranked by how much each blocks the core flow.

| # | Finding | Why it matters |
|---|---|---|
| F1 | **No outbound "call".** Conversations start only on wake word ("Hello Aria") or tap. No scheduler tells the mirror "it's 9:30, ring now" | The core flow begins with "senior receives a call". This is the largest product gap |
| F2 | **No staging.** Only production (Aliyun ECS + Atlas) and laptops. Mobile builds are local Gradle builds that bake the API origin in at build time | Nothing can be tested end to end safely; every real test risks production |
| F3 | **Memory is minimal.** `patient_memory` = up to 8 strings ≤200 chars, overwritten wholesale by the device (`v1/routes/tools.ts:59-84`). No source session, no category, no expiry, no caregiver view or delete, no server-side extraction | "Appropriate memory" needs provenance, limits on what is remembered (no health inferences), and family visibility |
| F4 | **Five conversation transports** (`ws` direct, `relay`, `http` turn-based, `webrtc`, native turn-based) plus an omni→cn→audio→turn-based fallback ladder. `useDirectRealtimeConversation.ts` alone is 1,765 lines | Highest-maintenance area; each transport behaves differently; bugs fixed in one recur in another |
| F5 | **No conversation-quality evaluation.** Tests cover turn-taking logic, not what Aria says, latency, language match, or banned clinical words in live speech | Multilingual quality is the product; today it is judged by ear |
| F6 | **Prompts only in English and Chinese.** Malay, Tamil, Cantonese, Hokkien rely on the model following a language hint | Singapore seniors commonly speak dialects or mix languages |
| F7 | **Family connection is one-way.** Family messages can be scheduled to play on the mirror; there is no reply, voice note back, or "share a moment" | "Meaningful family connection" is thin |
| F8 | **CLAUDE.md / ARCHITECTURE doc are stale** in places (claims no CI; claims caregiver still depends on legacy API) | Future agents will act on wrong facts |
| F9 | **Legacy API still mounted when `ENABLE_LEGACY_API=true`**, with no authentication (see R1) | Security, and two weeks from its own sunset date |
| F10 | **4xx business errors are not logged**; debugging means querying Mongo | Slow incident diagnosis |
| F11 | **Expo push relays through Expo's US servers**; FCM direct not implemented | Data-flow disclosure and reliability from a China-region host |
| F12 | Repo carries ~40 MB of binary docs and 584 archived Python files | Noise for agents; not a blocker |

## 4. Keep, change, retire

| Component | Verdict |
|---|---|
| `reflexion-server` v1 API, auth model, idempotency, outbox, status engine, privacy module | **Keep.** It is the strongest part. Extend, don't replace |
| MongoDB (raw driver, replica set) | **Keep.** Schema is centralised in `collections.ts`; transactions are used correctly |
| Mirror app (Expo/RN, Android + Linux Electron) | **Keep**, but **converge on two transports**: direct `ws` (production) + turn-based `http` fallback. Freeze `webrtc` and `relay` (relay stays for browser dev only) |
| Caregiver app (Expo/RN, v1) | **Keep.** Remove the remaining legacy sign-in dependency |
| Admin web | **Keep** as the operator console; add staging tools (synthetic personas, resend call) |
| Legacy root routes (`src/routes/*`) | **Retire.** Turn off in staging now; in production after the product owner confirms no installed caregiver build still needs them |
| `caregiver-web/` prototype, `_archived/`, `hardware/SoundRecorder/` | Leave in place, ignore. Optionally move binaries out of the repo later |
| Qwen omni realtime | **Keep** as the voice engine, but pin the region policy (see R2) |

## 5. Risk register

| ID | Risk | Severity | Evidence | Mitigation |
|---|---|---|---|---|
| R1 | **Tokenless legacy routes expose patient data.** E.g. `GET /nurse-patient-config/latest?nurseId=` returns a caregiver's name, email, phone and patients; `POST /patient-summary {patientId}` returns an AI summary of a patient's transcript and spends Qwen credit. Only an id is required | **Critical** (if `ENABLE_LEGACY_API=true` in production, which the docs say it is) | `src/routes/nurse-patient-config/latest.ts:14-20`, `src/routes/patient-summary.ts` | Off in staging from day one. Product owner decides production cut-off (D5) |
| R2 | **Singapore seniors' voice may be processed in mainland China.** Default region is `cn`; a device's region is picked by latency probe, not residency; the fallback ladder deliberately retries Beijing and the `audio` tier is Beijing-only. Alibaba's Singapore scope is "International/Global" and its docs do not say inference stays out of mainland China | **High** (PDPA Transfer Limitation Obligation; family trust) | `v1/platform/qwen.ts`, `v1/platform/region.ts:74-90`, `app.ts:40` | Decide a residency policy (D3). For staging: Singapore region only, no cn fallback |
| R3 | **Clinical-signal tagging without a regulatory position.** Transcript turns carry tags like `episodic_memory`, `executive_function`; a research anomaly path can open review cases | Medium-High (HSA software-as-medical-device classification depends on intended use and claims) | `v1/routes/sessions.ts:22-26`, `docs/regulatory/` | Keep backend-only; written intended-use statement before any marketing claim (D7) |
| R4 | **LLM free text reaches caregivers** (daily summary) with a "avoid diagnosis" instruction but no output filter | Medium | `src/routes/patient-summary.ts:16-18` | Post-generation banned-term check + fixed fallback text; covered by eval suite |
| R5 | **Single copy of production secrets** (`.env` only on the server, lost once) | Medium | `CLAUDE.md`, ARCHITECTURE appendix | Secrets manager or encrypted backup, owner-held |
| R6 | **No staging = every fix is tested in production** | High (process) | No staging config anywhere | M0 |
| R7 | **Device unlink takes effect only at next conversation-screen mount** | Low-Medium | ARCHITECTURE appendix | Re-verify on heartbeat |
| R8 | Admin tokens stored in `localStorage`; loopback origins always CORS-allowed | Low | `admin-web/src/api.ts`, `app.ts:68-75` | Acceptable for pilot; revisit with CSP |
| R9 | Bus factor: 152 of 162 commits by one engineer | High (organisational) | `git log` | These docs; agent workflow; CI on every package |

## 6. Unsupported assumptions to flag

- "Senior receives a call" is ambiguous: a mirror that rings at a set time, a phone call, or a WhatsApp call
  are three different systems. The repo implements none of them. See D1.
- "Dearly" vs "Reflexion": treated as one product. If Dearly is a new, phone-based product, most of the mirror
  work does not transfer, but the backend still does.
- Production state (env flags, number of live patients, installed app versions) could not be observed and
  must be confirmed by the owner.
- Qwen language coverage for Hokkien, Teochew, Cantonese, Malay and Tamil is **not documented** on the
  current model page (it lists "60+ input languages" without names). Must be measured, not assumed.

## Sources

- Alibaba Cloud Model Studio, regions and deployment scopes: https://www.alibabacloud.com/help/en/model-studio/regions
- Alibaba Cloud, qwen3.5-omni-flash-realtime (regions, pricing; page updated 2026-12-17): https://www.alibabacloud.com/help/en/model-studio/qwen3-5-omni-flash-realtime
- PDPC Advisory Guidelines, Transfer Limitation Obligation: https://www.pdpc.gov.sg/-/media/Files/PDPC/PDF-Files/Advisory-Guidelines/the-transfer-limitation-obligation---ch-19-(270717).pdf
