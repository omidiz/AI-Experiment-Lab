export interface BenchResult {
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
  | { type: "result"; result: BenchResult }
  | { type: "error"; message: string };
