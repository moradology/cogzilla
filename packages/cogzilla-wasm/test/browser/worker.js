import { checkPackage } from './check.js';
self.onmessage = async ({ data: { base, wasmUrl } }) => {
  try { await checkPackage(base, { wasmUrl }); self.postMessage(true); }
  catch (error) { self.postMessage(error.stack ?? String(error)); }
};
