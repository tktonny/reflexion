import assert from 'node:assert/strict'
import test from 'node:test'
import request from 'supertest'

import { LEGACY_PRODUCTION_ACKNOWLEDGEMENT, createApp, legacyApiEnabled } from './app.js'

/**
 * The legacy root routes take identity from a nurseId in the query or body, with no token. They are confirmed
 * off in production. These tests are the regression net that keeps them off: by default, and in production
 * even when ENABLE_LEGACY_API=true is set by mistake. No database is needed: an unmounted route 404s before any
 * handler runs, and no test here mounts them.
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
] as const

test('legacy routes are off unless ENABLE_LEGACY_API is exactly "true"', () => {
  assert.equal(legacyApiEnabled({}), false)
  assert.equal(legacyApiEnabled({ ENABLE_LEGACY_API: '1' }), false)
  assert.equal(legacyApiEnabled({ ENABLE_LEGACY_API: 'TRUE' }), false)
  assert.equal(legacyApiEnabled({ ENABLE_LEGACY_API: 'true', NODE_ENV: 'test' }), true)
})

test('production ignores ENABLE_LEGACY_API=true without the written acknowledgement', () => {
  const errors: unknown[] = []
  const original = console.error
  console.error = (...args: unknown[]) => { errors.push(args) }
  try {
    assert.equal(legacyApiEnabled({ ENABLE_LEGACY_API: 'true', NODE_ENV: 'production' }), false)
    assert.equal(legacyApiEnabled({ ENABLE_LEGACY_API: 'true', NODE_ENV: 'production', ALLOW_LEGACY_API_IN_PRODUCTION: 'yes' }), false)
    assert.equal(errors.length, 2)
    assert.equal(
      legacyApiEnabled({ ENABLE_LEGACY_API: 'true', NODE_ENV: 'production', ALLOW_LEGACY_API_IN_PRODUCTION: LEGACY_PRODUCTION_ACKNOWLEDGEMENT }),
      true,
    )
  } finally {
    console.error = original
  }
})

for (const env of [
  { label: 'by default', vars: { ENABLE_LEGACY_API: undefined, NODE_ENV: 'test' } },
  { label: 'in production with the flag set by mistake', vars: { ENABLE_LEGACY_API: 'true', NODE_ENV: 'production', ALLOW_LEGACY_API_IN_PRODUCTION: undefined } },
]) {
  test(`legacy patient-data routes answer 404 ${env.label}`, async () => {
    await withEnv(env.vars, async () => {
      const original = console.error
      console.error = () => {}
      try {
        const app = createApp()
        for (const [method, path] of LEGACY_PATHS) {
          const response = await request(app)[method](path).send({ nurseId: '000000000000000000000000', patientId: 'x' })
          assert.equal(response.status, 404, `${method.toUpperCase()} ${path}`)
          assert.equal(response.headers.deprecation, undefined)
        }
      } finally {
        console.error = original
      }
    })
  })
}
