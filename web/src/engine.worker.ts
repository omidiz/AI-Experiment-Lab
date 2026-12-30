/// <reference lib="webworker" />
import { loadPyodide, version } from "pyodide";
import type { WorkerMessage } from "./protocol";

// The engine is the very same Python source that runs natively, bundled as text.
const sources = import.meta.glob<string>("../../src/evolab/*.py", {
  query: "?raw",
  import: "default",
  eager: true,
});

const send = (message: WorkerMessage) => self.postMessage(message);

async function main() {
  const pyodide = await loadPyodide({
    indexURL: `https://cdn.jsdelivr.net/pyodide/v${version}/full/`,
    packages: ["numpy"],
  });
  pyodide.FS.mkdirTree("/lib/engine/evolab");
  for (const [path, text] of Object.entries(sources)) {
    pyodide.FS.writeFile(`/lib/engine/evolab/${path.split("/").pop()}`, text);
  }
  const json: string = pyodide.runPython(`
import json, sys
sys.path.insert(0, "/lib/engine")
from evolab.bench import bench
json.dumps([bench(policy="network"), bench(policy="greedy"), bench(policy="social")])
`);
  send({ type: "result", results: JSON.parse(json) });
}

main().catch((error: unknown) => send({ type: "error", message: String(error) }));
