# Server security remediation, December 2026

Two draft PRs, independent of each other, both against `main`:

| PR | Branch | What it changes | Production effect |
|---|---|---|---|
| Dependency advisories (this doc's PR) | `claude/project-thread-ohh0wb` | express 4.22.3, mongodb driver 6 → 7, lockfile updates; unreadable request bodies answer a non-retryable 4xx | New dependency versions in the API and worker |
| #62 | `claude/project-thread-hdq4s5` | Legacy unauthenticated routes are left out of the production build | None if legacy is already off (owner confirmed it is) |

They touch different lines of `package.json` and merge cleanly. Merged together locally: typecheck, 174/174 tests, `npm audit` 0, build and boundary check all pass.

## The seven advisories

`npm audit` in `reflexion-server/` reported 7 packages (2 critical, 2 high, 3 moderate). CI runs `npm audit --audit-level=moderate`, so the server job fails on `main` today. The other packages (mirror-app, caregiver-app, admin-web) have their own audit findings; they are not part of these seven and have no audit step in CI.

"Reachable" means an attacker can trigger the vulnerable code in our deployment, judged from our source and the advisory's preconditions.

| Package (before → after) | Advisory | In production? | Reachable? | Evidence |
|---|---|---|---|---|
| body-parser 1.20.6 → 1.20.9 (via express) | GHSA-27r3-jxmh-p828, high: crash on gzip body with trailing bytes | Yes | **Yes, in principle.** `express.json()` runs before routing and auth, with `inflate` on by default (`src/app.ts`) | The exact crash did not reproduce in two probe designs on Node 24, so this is the advisory's claim, not a measured one. Reproduced instead: the same request got a **retryable 500** from the v1 error handler, a separate bug now fixed. `app.compressedBody.test.ts` pins a 400 and a process that keeps serving |
| proxy-addr 2.0.7 → 2.0.8 (via express) | GHSA-jqcg-44mw-7w3h, critical: IP spoofing via an IPv4-mapped IPv6 trust subnet | Yes | **No.** Needs a configured `trust proxy` subnet; ours is unset | `grep 'trust proxy' src` finds only a comment saying it is off |
| qs 6.15.2 → 6.16.3 (via express, superagent) | GHSA-4mjr-xmp4-gh2g, GHSA-x5fp-wj9c-mxmx, GHSA-6pq8-jhm2-2vcw, moderate DoS | Yes | **No.** Each needs `qs.stringify` on parsed input or the `comma` option; we use neither (express's parser keeps prototypes, but nothing re-stringifies the query) | `grep` for `qs`/`stringify(request.query)` in `src`: none |
| mongodb 6.21.0 → 7.10.1 (**major**) | GHSA-qmhq-mh7j-xr7c, critical: SRV lookup can redirect DB traffic | Yes | **Likely yes, if the production URI is `mongodb+srv://`** (normal for Atlas). Needs an attacker who controls DNS answers to the server; TLS does not stop it. No 6.x fix exists | Production URI form could not be checked from here (it lives only in the server `.env`) |
| ″ | GHSA-77w5-j825-v4qm, high: replies leak across users after a `timeoutMS` timeout | Yes | **No.** Needs `timeoutMS`; we never set it | `src/lib/mongo.ts` sets only pool size and retry options |
| ″ | GHSA-c5cf-gf4q-92vj, moderate: OIDC token leak | Yes | **No.** Needs `MONGODB-OIDC` auth | Not used |
| ip-address 10.4.0 → 10.7.7 (via geoip-lite) | 5 moderate parse/SSRF advisories | Installed, not loaded | **No.** geoip-lite's runtime (`lib/geoip.js`) never imports it; only its `updatedb` maintenance script does, on MaxMind CSV input | `grep require node_modules/geoip-lite/lib/*.js` |
| follow-redirects 1.16.0 → 1.16.3 | 3 high credential-header advisories | **No** (dev only, mongodb-memory-server binary download) | No | `npm audit --omit=dev` listed 5, not 7 |
| semver 6.3.1/7.8.5 → 6.3.2/7.8.6 | GHSA-rfgr-cjwv-66j6, moderate ReDoS | **No** (dev only) | No | ″ |

So: one real risk to fix now (the database driver, under a DNS attacker), one crash path the advisory reports but we could not reproduce, and five that are not reachable in our setup but still get patched so the audit stays meaningful.

### Why the driver major upgrade is safe here

The 7.0 breaking changes ([upgrade guide](https://www.mongodb.com/docs/drivers/node/current/reference/upgrade/)) are: Node 16/18 dropped (we run 24; 7.10 needs ≥20.19), MongoDB server ≥4.4 from 7.6 (the runbook requires the 7.0 series), cursor `transform`, default `batchSize`, `FindOptions<T>`, per-operation `retryWrites`, `ClientSession.transaction`, `MONGODB-CR`/AWS auth changes and removed metadata options. `grep` over `src` finds none of these used; `retryWrites` is set as a client option, which is still supported. bson 7 does not change stored data, so nothing in the database changes and rollback is code-only.

Tested: the full suite, including the multi-document transaction paths (pairing claim, credential exchange, session completion) on a real single-node replica set (MongoDB 7.0), 165/165 on this branch versus 161/161 on `main`. The difference is the 4 new tests.

Not tested here: a real Atlas `mongodb+srv://` connection with TLS. The first command of the deployment below checks that before anything restarts.

## Other findings (not fixed in these PRs)

- **The rate limiter treats every client as one.** `src/v1/platform/rateLimit.ts` keys on `request.ip`, and with `trust proxy` off behind nginx that is always nginx's address. The `/api/v1/auth` limit (default 20/min) is therefore shared by all users: easy to exhaust for everyone, and no protection per client. The fix (`trust proxy` set to the exact nginx hop, or keying on `getClientIp`) changes which code proxy-addr runs, so it should be its own reviewed change.
- **The caregiver app's legacy sign-in cannot work in production.** CLAUDE.md says the caregiver app signs in through legacy first and treats v1 as best effort. With legacy already off in production, that is true today, before either PR. PR 62 only makes it permanent. Any production caregiver build therefore has to sign in through v1.
- **`NODE_ENV` in production is unknown.** CORS and the object-store HTTPS check depend on it. PR 62 no longer does.
- `test:coverage:phase3` (85.25%) and `test:coverage:api` (90.00% read as below 90) already fail on `main`, with the same figures on these branches. CI does not run them.

## Deployment plan (needs the product owner's approval; nothing here has been run)

Deploy PR 62 and this PR as two separate releases, PR 62 first: it changes no dependencies, so if anything goes wrong the cause is clear. Each release takes about 15 minutes, with seconds of API downtime during the restart.

On the production server, in the repo checkout:

1. **Keep the current release for rollback.**
   `cp -a reflexion-server ../reflexion-server.prev-$(date +%Y%m%d)` (includes `node_modules`, `dist` and `.env`), and note `git rev-parse HEAD`.
2. **Fetch and install the new code.** Check out the merged `main`, then in `reflexion-server/`: `npm ci --include=dev` and `npm run typecheck`.
3. **Build into a clean folder.** `rm -rf dist && npm run build`. The build ends with the legacy boundary check. Removing `dist` first gets rid of old `dist/routes/*.js` files left by earlier builds. They would be unreachable anyway, but none should remain.
4. **Driver release only: test the database connection before restarting anything.** `npm run db:indexes` connects to Atlas with the new driver and is idempotent. If it fails (SRV, TLS, auth or server version), stop and restore step 1. Nothing is running the new code yet.
5. **Restart the API and worker together.** `pm2 restart reflexion-api reflexion-worker`.
6. **Verify.**
   - `npm run smoke:deployment -- --base=https://reflexion.production.tktonny.top`. It now also checks that legacy routes answer a plain 404.
   - `pm2 logs` for 10 minutes: look for driver errors, and confirm the worker still processes outbox events (`outbox_events` with state `pending` should not grow).
   - One synthetic check-in on a test mirror, end to end, if one is available.
7. Optional cleanup: delete `ENABLE_LEGACY_API` / `ALLOW_LEGACY_API_IN_PRODUCTION` from the server `.env`. After PR 62 they do nothing.

## Rollback

Neither PR changes stored data, indexes or the API contract (except that broken request bodies now get 400/413 instead of 500), so rollback is code-only:

1. `pm2 stop reflexion-api reflexion-worker`
2. Restore the folder from step 1, for example `mv reflexion-server reflexion-server.failed && mv ../reflexion-server.prev-YYYYMMDD reflexion-server`
3. `pm2 start reflexion-api reflexion-worker`, then rerun `smoke:deployment`.

Rolling back the driver release puts the SRV advisory back. Rolling back PR 62 puts the env-var switch back, but legacy stays off as long as `ENABLE_LEGACY_API` is not `true`.
