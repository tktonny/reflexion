import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, sep } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

import { findLegacyImports } from './scripts/checkLegacyBoundary.js'

const SRC = dirname(fileURLToPath(import.meta.url))

test('no production source outside src/routes imports the legacy routes', () => {
  assert.deepEqual(findLegacyImports(SRC, '.ts'), [])
})

test('the boundary check catches an import of the legacy folder, and ignores look-alike paths', () => {
  const root = mkdtempSync(join(tmpdir(), 'legacy-boundary-'))
  try {
    mkdirSync(join(root, 'routes'))
    mkdirSync(join(root, 'v1', 'routes'), { recursive: true })
    writeFileSync(join(root, 'routes', 'router.ts'), 'export const router = 1\n')
    writeFileSync(join(root, 'v1', 'routes', 'sessions.ts'), 'export const s = 1\n')
    writeFileSync(join(root, 'v1', 'router.ts'), "import { s } from './routes/sessions.js'\n")
    writeFileSync(join(root, 'routes', 'inside.ts'), "import { router } from './router.js'\n")
    writeFileSync(join(root, 'app.test.ts'), "import { router } from './routes/router.js'\n")
    assert.deepEqual(findLegacyImports(root, '.ts'), [])

    writeFileSync(join(root, 'app.ts'), "import { router } from './routes/router.js'\n")
    writeFileSync(join(root, 'v1', 'lazy.ts'), "const m = await import('../routes/router.js')\n")
    assert.deepEqual(findLegacyImports(root, '.ts').sort(), [
      'app.ts imports ./routes/router.js',
      join('v1', 'lazy.ts') + ' imports ../routes/router.js',
    ])
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('the production build program contains no file from src/routes', () => {
  // tsc pulls in any file an included file imports, so an exclude alone proves nothing: ask tsc what it compiles.
  const serverRoot = join(SRC, '..')
  const output = execFileSync(process.execPath, [join(serverRoot, 'node_modules', 'typescript', 'bin', 'tsc'), '-p', 'tsconfig.build.json', '--listFilesOnly'], {
    cwd: serverRoot,
    encoding: 'utf8',
  })
  const compiled = output.split('\n').filter((line) => line.startsWith(SRC))
  assert.ok(compiled.some((line) => line.endsWith(join('src', 'index.ts'))), 'expected the build to compile src/index.ts')
  assert.deepEqual(compiled.filter((line) => line.startsWith(join(SRC, 'routes') + sep)), [])
})
