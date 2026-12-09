// Exercise the distribution from a fresh app outside the repository.
import { execFileSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkg = fileURLToPath(new URL('..', import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), 'cogzilla-wasm-browser-'));
function run(program, args, cwd = tmp) { execFileSync(program, args, { cwd, stdio: 'inherit' }); }
try {
  run('npm', ['pack', '--pack-destination', tmp], pkg);
  writeFileSync(join(tmp, 'package.json'), JSON.stringify({ private: true, type: 'module' }));
  run('npm', ['install', '--no-audit', '--no-fund', './cogzilla-wasm-0.15.0.tgz', 'typescript', 'vite', 'playwright']);
  cpSync(join(pkg, 'test/browser'), join(tmp, 'app'), { recursive: true });
  cpSync(join(pkg, 'test/fixtures.mjs'), join(tmp, 'fixtures.mjs'));
  const types = readFileSync(join(pkg, 'test/types.ts'), 'utf8').replace('../src/index.js', '@cogzilla/wasm');
  writeFileSync(join(tmp, 'types.ts'), types);
  const tsconfig = JSON.parse(readFileSync(join(pkg, 'tsconfig.json'), 'utf8'));
  writeFileSync(join(tmp, 'tsconfig.json'), JSON.stringify({ ...tsconfig, include: ['types.ts'] }));
  run(process.execPath, ['node_modules/typescript/bin/tsc', '-p', '.']);
  run(process.execPath, ['../node_modules/vite/bin/vite.js', 'build', '--base=/maps/'], join(tmp, 'app'));
  if (!process.argv.includes('--build-only')) {
    run(process.execPath, ['node_modules/playwright/cli.js', 'install', 'chromium']);
    run(process.execPath, ['run.mjs'], join(tmp, 'app'));
  }
} finally { rmSync(tmp, {recursive: true, force: true}); }
