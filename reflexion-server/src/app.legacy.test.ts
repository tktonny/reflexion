import assert from 'node:assert/strict'
import test from 'node:test'
import request from 'supertest'

import { createApp } from './app.js'
import { legacyApi } from './routes/legacyApi.js'

/**
 * The legacy root routes take identity from a nurseId in the query or body, with no token. Production must never
 * serve them. dist/index.js calls createApp() with no options, and the production build does not contain
 * src/routes/, so no environment variable can turn them on. These tests pin the runtime half of that: createApp()
 * answers 404 on legacy paths under any env, including the variables that used to enable them. No database is
 * needed: an unmounted route 404s before any handler runs.
 */
async function withEnv(env: Record<string, string | undefined>, run: () => Promise<void> | void) {
  const previous = { ...process.env }
  for (const [key, value] of Object.entries(env)) {
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
  try {
    await run()
  } finally {
    process.env = previous
  }
}

const LEGACY_PATHS = [
  ['get', '/nurse-patient-config/latest?nurseId=000000000000000000000000'],
  ['post', '/auth/sign-in'],
  ['post', '/patient-summary'],
  ['get', '/conversation-session-counts'],
  ['post', '/api/qwen-token'],
] as const

const ENVIRONMENTS: Record<string, string | undefined>[] = [
  {},
  { NODE_ENV: 'production', ENABLE_LEGACY_API: 'true' },
  { NODE_ENV: 'production', ENABLE_LEGACY_API: 'true', ALLOW_LEGACY_API_IN_PRODUCTION: 'unauthenticated-patient-data' },
  { NODE_ENV: undefined, ENABLE_LEGACY_API: 'true' },
  { NODE_ENV: 'development', ENABLE_LEGACY_API: 'true' },
]

for (const env of ENVIRONMENTS) {
  test(`createApp() serves no legacy route with env ${JSON.stringify(env)}`, async () => {
    await withEnv(env, async () => {
      const app = createApp()
      for (const [method, path] of LEGACY_PATHS) {
        const response = await request(app)[method](path).send({ nurseId: '000000000000000000000000' })
        assert.equal(response.status, 404, `${method.toUpperCase()} ${path} answered ${response.status}`)
        assert.equal(response.headers.deprecation, undefined)
      }
    })
  })
}

test('the 404s above are meaningful: the same paths are mounted when the legacy router is passed in', async () => {
  const response = await request(createApp({ legacyApi: legacyApi() })).post('/patient-summary').send({})
  assert.notEqual(response.status, 404)
  assert.equal(response.headers.deprecation, 'true')
})
