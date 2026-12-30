export interface BenchResult {
  policy: "network" | "greedy";
  numpy: string;
  steps: number;
  agents: number;
  worlds: number;
  steps_per_second: number;
  eaten: number[];
  position: number[];
  energy: number[];
}

export type WorkerMessage =
  | { type: "result"; results: BenchResult[] }
  | { type: "error"; message: string };
