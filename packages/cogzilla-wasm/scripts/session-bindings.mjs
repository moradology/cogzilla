// wasm-bindgen --target web keeps its instance and memory views in module scope.
// Put those variables in a factory so each renderer can release its entire engine.
// Preserve the original exports for consumers of the low-level pkg subpath.
import { readFileSync, writeFileSync } from 'node:fs';
const path = new URL('../pkg/cogzilla_wasm.js', import.meta.url);
const types = new URL('../pkg/cogzilla_wasm.d.ts', import.meta.url);
const source = readFileSync(path, 'utf8');
if (!source.includes('export function createSessionBindings()')) {
  const names = [];
  const footer = 'export { initSync, __wbg_init as default };';
  if (!source.includes(footer) || /^import /m.test(source)) {
    throw new Error('Unexpected wasm-bindgen web glue. Check the session factory before packaging.');
  }
  const body = source.replace(footer, '').replace(/^export (function|class) (\w+)/gm,
    (_, kind, name) => { names.push(name); return kind + ' ' + name; });
  if (/^export /m.test(body)) throw new Error('Unrecognized wasm-bindgen export');
  const members = [...names, 'initSync'].join(', ');
  writeFileSync(path, 'export function createSessionBindings() {\n' + body +
    '\nreturn { ' + members + ', legacyZarrSelectors: true, default: __wbg_init };\n}\n' +
    'export const { ' + members + ', default: init } = createSessionBindings();\nexport default init;\n');
  writeFileSync(types, readFileSync(types, 'utf8') +
    '\nexport function createSessionBindings(): Omit<typeof import("./cogzilla_wasm.js"), "createSessionBindings">;\n');
}
const { copyFileSync } = await import('node:fs');
const { execFileSync } = await import('node:child_process');
copyFileSync(new URL('./coordinate-label.js', import.meta.url), new URL('../pkg/coordinate-label.js', import.meta.url));
execFileSync('python3', ['../../scripts/generate_third_party_licenses.py', '--package', 'cogzilla-wasm',
  '--target', 'wasm32-unknown-unknown', '--output', './pkg/THIRD-PARTY-LICENSES.txt'], { stdio: 'inherit' });
