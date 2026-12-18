import { Router } from 'express'
import { router } from './router.js'

/**
 * The legacy root routes, with their Deprecation and Sunset headers. Development and tests only: nothing outside
 * src/routes/ may import this folder (src/scripts/checkLegacyBoundary.ts enforces it), and the production build
 * leaves the folder out, so dist/index.js cannot mount it.
 */
export function legacyApi(): Router {
  const legacy = Router()
  legacy.use((_request, response, next) => {
    response.setHeader('Deprecation', 'true')
    response.setHeader('Sunset', process.env.LEGACY_API_SUNSET || 'Thu, 31 Dec 2026 23:59:59 GMT')
    next()
  })
  legacy.use(router)
  return legacy
}
