import 'dotenv/config'
import { createApp } from '../app.js'
import { closeMongo } from '../lib/mongo.js'
import { legacyApi } from './legacyApi.js'

// Local development only: the API plus the unauthenticated legacy routes, for running the old caregiver client
// against a local database. This file is not compiled into dist/, so it can only be started from source with
// `npm run dev:legacy`. It refuses a production environment as a second line of defence.
if (process.env.NODE_ENV === 'production') {
  console.error('dev:legacy refuses NODE_ENV=production: the legacy routes are unauthenticated.')
  process.exit(1)
}

const port = Number(process.env.PORT || 3001)
const host = process.env.HOST || '127.0.0.1'

const server = createApp({ legacyApi: legacyApi() }).listen(port, host, () => {
  console.log(`reflexion-server (with legacy routes, development only) listening on http://${host}:${port}`)
})

async function shutdown() {
  server.close(async () => {
    await closeMongo()
    process.exit(0)
  })
}

process.on('SIGINT', shutdown)
process.on('SIGTERM', shutdown)
