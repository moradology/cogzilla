import { checkPackage } from './check.js';
import binary from '@cogzilla/wasm/pkg/cogzilla_wasm_bg.wasm?url';
const base = new URL(location.href).searchParams.get('fixture');
window.checkPackage = async () => {
  await checkPackage(base + '/main');
  const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  try {
    await new Promise((resolve, reject) => {
      worker.onmessage = ({data}) => data === true ? resolve() : reject(new Error(data));
      worker.onerror = event => reject(new Error(event.message));
      worker.postMessage({ base: base + '/worker', wasmUrl: new URL(binary, location.href).href });
    });
  } finally { worker.terminate(); }
};
