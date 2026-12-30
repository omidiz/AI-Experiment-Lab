export interface BenchResult {
  policy: "network" | "greedy" | "social";
  numpy: string;
  steps: number;
  agents: number;
  worlds: number;
  steps_per_second: number;
  eaten: number[];
  gifts: number[];
  attacks: number[];
  heavy_eaten: number[];
  position: number[];
  energy: number[];
}

export type WorkerMessage =
  | { type: "result"; results: BenchResult[] }
  | { type: "error"; message: string };
