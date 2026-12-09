import { readFileSync, statSync } from 'node:fs';

const glue = new URL('../pkg/cogzilla_wasm.js', import.meta.url);
const binary = new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url);
if (!statSync(binary, { throwIfNoEntry: false })?.isFile() ||
    !statSync(glue, { throwIfNoEntry: false })?.isFile() ||
    !readFileSync(glue, 'utf8').includes('export function createSessionBindings()')) {
  throw new Error('Run npm run build:wasm to generate the binary and session bindings before packing.');
}
