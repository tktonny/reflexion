import { readdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

/**
 * The legacy routes are unauthenticated, so they live only in `routes/` and nothing else may import that folder.
 * This rule is what lets the production build leave the folder out. It runs in two places:
 * - over src/ in the test suite (src/legacyBoundary.test.ts), so a new import fails `npm test`;
 * - over dist/ at the end of `npm run build`, so an artifact that could reach the legacy routes is never produced.
 * A stale dist/routes/ left by an older build is ignored: it is unreachable when nothing imports it.
 * Only literal specifiers are seen; this codebase has no dynamic imports, and a computed one would also be caught
 * by the build, because tsconfig.build.json does not compile routes/.
 */
const SPECIFIER = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|\brequire\s*\(\s*)['"](\.{1,2}\/[^'"]+)['"]/g

function sourceFiles(root: string, extension: string): string[] {
  const found: string[] = []
  for (const entry of readdirSync(root)) {
    const path = join(root, entry)
    if (statSync(path).isDirectory()) found.push(...sourceFiles(path, extension))
    else if (path.endsWith(extension)) found.push(path)
  }
  return found
}

export function findLegacyImports(root: string, extension: '.ts' | '.js'): string[] {
  const legacyDir = resolve(root, 'routes') + sep
  const violations: string[] = []
  for (const file of sourceFiles(root, extension)) {
    if (file.startsWith(legacyDir)) continue
    if (/\.test\.(ts|js)$/.test(file)) continue
    const text = readFileSync(file, 'utf8')
    for (const match of text.matchAll(SPECIFIER)) {
      const target = resolve(dirname(file), match[1])
      if (target.startsWith(legacyDir) || target === legacyDir.slice(0, -1)) {
        violations.push(`${relative(root, file)} imports ${match[1]}`)
      }
    }
  }
  return violations
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const distRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
  const violations = findLegacyImports(distRoot, '.js')
  if (violations.length) {
    console.error('Build refused: production code must not import the unauthenticated legacy routes.')
    for (const violation of violations) console.error(`  ${violation}`)
    process.exit(1)
  }
  console.log('Legacy boundary check passed: no compiled file outside routes/ imports it.')
}
