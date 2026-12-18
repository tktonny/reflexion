import assert from 'node:assert/strict'
import { once } from 'node:events'
import { request as httpRequest } from 'node:http'
import type { AddressInfo } from 'node:net'
import test from 'node:test'
import { gzipSync } from 'node:zlib'

import { createApp } from './app.js'

/**
 * GHSA-27r3-jxmh-p828: body-parser before 1.20.9 throws an uncaught exception when a gzip body is followed by
 * trailing bytes. express.json() runs before routing and before any auth, so one anonymous request could take
 * the whole API process down. These tests send that request to the real app over a real socket (supertest would
 * re-serialise a Buffer as JSON) and require a non-retryable 400 and a process that keeps serving.
 * No database is needed: the body is rejected before any route runs.
 */
async function withServer(run: (port: number) => Promise<void>) {
  const server = createApp().listen(0, '127.0.0.1')
  await once(server, 'listening')
  try {
    await run((server.address() as AddressInfo).port)
  } finally {
    server.closeAllConnections()
    server.close()
  }
}

function post(port: number, path: string, body: Buffer, headers: Record<string, string>) {
  return new Promise<{ status: number; text: string }>((resolve, reject) => {
    const req = httpRequest({ host: '127.0.0.1', port, path, method: 'POST', headers: { ...headers, 'Content-Length': String(body.length) } }, (res) => {
      let text = ''
      res.setEncoding('utf8')
      res.on('data', (chunk) => { text += chunk })
      res.on('end', () => resolve({ status: res.statusCode ?? 0, text }))
    })
    req.on('error', reject)
    req.end(body)
  })
}

const GZIP_JSON = { 'Content-Type': 'application/json', 'Content-Encoding': 'gzip' }

test('a gzip JSON body with trailing bytes is rejected with a 400 and the process keeps serving', async () => {
  const uncaught: unknown[] = []
  const onUncaught = (error: unknown) => { uncaught.push(error) }
  process.on('uncaughtException', onUncaught)
  try {
    await withServer(async (port) => {
      const hostile = Buffer.concat([gzipSync(Buffer.from('{"email":"a@example.invalid"}')), Buffer.from('trailing-garbage')])
      const response = await post(port, '/api/v1/auth/sign-in', hostile, GZIP_JSON)
      assert.equal(response.status, 400, response.text)
      assert.equal(JSON.parse(response.text).error.code, 'INVALID_REQUEST_BODY')
      assert.equal(JSON.parse(response.text).error.retryable, false)

      await new Promise((resolve) => setTimeout(resolve, 50))
      const after = await post(port, '/__no_such_route__', gzipSync(Buffer.from('{}')), GZIP_JSON)
      assert.equal(after.status, 404)
    })
  } finally {
    process.off('uncaughtException', onUncaught)
  }
  assert.deepEqual(uncaught, [], 'the hostile body must not raise an uncaught exception')
})

test('a well-formed gzip JSON body is still parsed', async () => {
  await withServer(async (port) => {
    // Parsed fine, then 404 because the route does not exist: not a 400 or 415 from the body parser.
    const response = await post(port, '/__no_such_route__', gzipSync(Buffer.from('{"ok":true}')), GZIP_JSON)
    assert.equal(response.status, 404, response.text)
  })
})

test('an unparseable JSON body on /api/v1 is a non-retryable 400, not a retryable 500', async () => {
  await withServer(async (port) => {
    const response = await post(port, '/api/v1/auth/sign-in', Buffer.from('{not json'), { 'Content-Type': 'application/json' })
    assert.equal(response.status, 400, response.text)
    assert.deepEqual(
      { code: JSON.parse(response.text).error.code, retryable: JSON.parse(response.text).error.retryable },
      { code: 'INVALID_REQUEST_BODY', retryable: false },
    )
  })
})

test('a body over the 1 MB limit on /api/v1 is a 413', async () => {
  await withServer(async (port) => {
    const response = await post(port, '/api/v1/auth/sign-in', Buffer.from(JSON.stringify({ pad: 'x'.repeat(1_100_000) })), { 'Content-Type': 'application/json' })
    assert.equal(response.status, 413, response.text)
  })
})
