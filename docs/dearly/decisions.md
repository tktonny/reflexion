# Decisions

Agents: check here before acting. An *Open* decision blocks the work that depends on it; work on the
recommended option only where it is reversible and say so in the PR.

## Open — need the product owner

| ID | Question | Options | Recommendation | Blocks |
|---|---|---|---|---|
| D1 | What does "the senior receives a call" mean? | (a) the mirror rings at a scheduled time; (b) a real phone call (PSTN/telephony provider); (c) WhatsApp/app call | **(a)**: reuses the whole existing system. (b) or (c) is a new product surface: telephony provider, phone-line audio quality, caller-ID consent, different cost model | M2 |
| D2 | Is Dearly the same product as Reflexion (smart mirror), or a new one? | same / new | Same, rename only in user-facing text later | everything |
| D3 | Voice-data residency for Singapore patients | Singapore scope only, no China fallback / allow China fallback / decide per patient with consent | **Singapore only**. Costs ~21% more per audio token (list price) and removes the Beijing fallback tier | M0, M3 |
| D4 | Where does staging run? | Second Aliyun ECS (Singapore) + separate Atlas project / another cloud | Mirror production's layout in Singapore so staging tests the same topology | M0 |
| D5 | When is the tokenless legacy API turned off in production? Its own sunset date is **2026-12-31** | Now / at sunset / later | Off in staging immediately. Production: as soon as you confirm no installed caregiver build still uses it (the current app code doesn't) | M6, security |
| D6 | Memory policy: which categories may Aria remember, for how long, can family see and delete them? | | Allowlist: people, interests, plans, preferences. No health, medication, cognition. 90-day expiry unless refreshed. Family can view and delete | M4 |
| D7 | Intended-use statement for longitudinal speech-pattern exploration (HSA SaMD position) | | Write it before any external claim; keep signals backend-only | external claims |
| D8 | Push delivery: keep Expo push (via Expo's US servers) or move to FCM/APNs direct? | | Keep Expo for staging; decide before pilot | M6 |
| D9 | Exact words Aria uses when a senior mentions an emergency or distress | | Owner (medical founder) writes the script; agents implement verbatim | M3 |
| D10 | Staging deploy procedure: may agents deploy to staging after owner approves a PR? | yes / no | Yes for staging only; production stays owner-only | M0 onward |

## Taken

| Date | Decision | By |
|---|---|---|
| 2026-12-17 | Discovery is read-only; no rewrite assumed; production and `main` untouched | Product owner (thread brief) |
| 2026-12-17 | No real patient data in development, tests or agent context | Product owner (thread brief) |
| (pre-existing) | Not diagnostic: caregivers see 4 reassurance states and warm text only | Product (CLAUDE.md) |
