import type { WorkerMessage } from "./protocol";

const status = document.querySelector<HTMLOutputElement>("#status")!;

function show(state: "done" | "error", text: string, detail = "") {
  status.textContent = text;
  status.dataset.detail = detail;
  status.dataset.state = state;
}

const worker = new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module" });
worker.onmessage = ({ data }: MessageEvent<WorkerMessage>) => {
  if (data.type === "error") {
    show("error", `The engine could not start: ${data.message}`);
    return;
  }
  const { agents, steps_per_second } = data.results[0];
  show(
    "done",
    `${Math.round(steps_per_second)} steps per second with ${agents} neural networks`,
    JSON.stringify(data.results),
  );
};
worker.onerror = (event) => show("error", `The engine could not start: ${event.message}`);
