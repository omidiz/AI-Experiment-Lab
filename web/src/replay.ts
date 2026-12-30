// Reads the files written by src/evolab/replay.py. Free of DOM code, so tests can import it.

export interface World {
  size: number;
  agents: number;
  food: number;
  steps: number;
  /** Side of the area in which heavy food is shared. */
  heavy_radius: number;
  vision: number;
  max_turn: number;
}

export interface Inputs {
  sectors: number;
  food: number;
  others: number;
  energy: number;
  speed: number;
  /** Start of the senses for heavy food, where it exists. */
  heavy: number | null;
  size: number;
  /** Number of decisions: speed, turn and, where possible, whether to give and to attack. */
  outputs: number;
  give: number | null;
  attack: number | null;
}

export interface BaseReplay {
  motion: string;
  mind: string;
  eaten: number;
  alive: number;
  /** Family number of every creature, where families matter. */
  relatives?: number[];
}

export interface BaseIndex {
  world: World;
  hidden: number;
  inputs: Inputs;
}

export interface GenerationReplay extends BaseReplay {
  generation: number;
}

export interface ForagingIndex extends BaseIndex {
  replayed_run: string;
  replays: GenerationReplay[];
  history: Record<string, number[]>;
  baselines: Record<string, number>;
  tested: { worlds: number; runs: number; first_generation: number; last_generation: number };
}

export interface StudyReplay extends BaseReplay {
  condition: string;
  family: number;
  gifts: number;
  attacks: number;
  heavy_eaten: number;
}

export interface Condition {
  means: Record<string, number>;
  family: number;
  relatedness: number;
  seeds: number[];
  values: number[];
  interval_95: [number, number];
}

export interface Result {
  conditions: Record<string, Condition>;
}

export interface StudyIndex extends BaseIndex {
  generations: number;
  replays: StudyReplay[];
  results: Record<string, Result>;
}

type Numbers = Uint8Array | Uint16Array | Float32Array;
interface Entry {
  name: string;
  type: "u1" | "u2" | "f4";
  shape: number[];
}

export async function unpack(data: ArrayBuffer): Promise<Record<string, Numbers>> {
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  const raw = await new Response(stream).arrayBuffer();
  const view = new DataView(raw);
  let start = 4 + view.getUint32(0, true);
  const header: Entry[] = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, start - 4)));
  const arrays: Record<string, Numbers> = {};
  for (const { name, type, shape } of header) {
    const count = shape.reduce((a, b) => a * b, 1);
    if (type === "f4") {
      const values = new Float32Array(count);
      for (let i = 0; i < count; i++) values[i] = view.getFloat32(start + 4 * i, true);
      arrays[name] = values;
      start += 4 * count;
      continue;
    }
    // Differences along the last axis, low bytes first; typed arrays wrap around like NumPy does.
    const values = type === "u2" ? new Uint16Array(count) : new Uint8Array(count);
    const bytes = new Uint8Array(raw, start, count * values.BYTES_PER_ELEMENT);
    const row = shape[shape.length - 1];
    for (let i = 0; i < count; i++) {
      const change = type === "u2" ? bytes[i] | (bytes[count + i] << 8) : bytes[i];
      values[i] = change + (i % row === 0 ? 0 : values[i - 1]);
    }
    arrays[name] = values;
    start += bytes.length;
  }
  return arrays;
}

const FULL = 65536;

/** Where every item was in every frame: frame, item, xy. ``regrown`` lists step, item, x, y. */
function follow(first: Numbers, regrown: Numbers, frames: number): Uint16Array {
  const row = first.length;
  const places = new Uint16Array(frames * row);
  places.set(first);
  const events = regrown.length / 4;
  for (let frame = 1, e = 0; frame < frames; frame++) {
    const here = frame * row;
    places.copyWithin(here, here - row, here);
    for (; e < events && regrown[e] === frame; e++) {
      const item = regrown[events + e];
      places[here + 2 * item] = regrown[2 * events + e];
      places[here + 2 * item + 1] = regrown[3 * events + e];
    }
  }
  return places;
}

/** Events (step, from, to) as a table, frame by agent: whom each one acted on, or -1. */
function targets(events: Numbers | undefined, frames: number, agents: number) {
  const table = new Int16Array(frames * agents).fill(-1);
  const total = new Uint32Array(frames);
  const count = (events?.length ?? 0) / 3;
  for (let frame = 0, e = 0; frame < frames; frame++) {
    for (; events && e < count && events[e] === frame; e++) {
      table[frame * agents + events[count + e]] = events[2 * count + e];
    }
    total[frame] = e;
  }
  return { table, total };
}

/** Difference on a circle of 65536 units, from -32768 to 32767. */
const around = (from: number, to: number) => ((to - from) << 16) >> 16;

/** Everything needed to draw one world at any moment. Angles are radians, lengths world units. */
export class Motion {
  readonly frames: number;
  private readonly position: Numbers;
  private readonly heading: Numbers;
  private readonly energies: Numbers;
  readonly items: number;
  readonly heavyItems: number;
  private readonly food: Uint16Array;
  private readonly heavy: Uint16Array;
  private readonly eatenBy: Uint16Array; // frame, agent
  readonly eatenTotal: Uint16Array;
  readonly alive: Uint16Array;
  readonly mealFrames: number[][]; // per agent, ascending
  readonly giftsTotal: Uint32Array;
  readonly attacksTotal: Uint32Array;
  readonly heavyTotal: Uint32Array;
  private readonly receivers: Int16Array;
  private readonly victims: Int16Array;

  constructor(
    arrays: Record<string, Numbers>,
    readonly agents: number,
    readonly size: number,
  ) {
    this.position = arrays.position;
    this.heading = arrays.heading;
    this.energies = arrays.energy;
    const frames = (this.frames = this.heading.length / agents);

    const none = new Uint16Array(0);
    const { regrown, meals, first_food, first_heavy = none, heavy_regrown = none } = arrays;
    this.items = first_food.length / 2;
    this.food = follow(first_food, regrown, frames);
    this.heavyItems = first_heavy.length / 2;
    this.heavy = follow(first_heavy, heavy_regrown, frames);
    this.heavyTotal = new Uint32Array(frames);
    const shared = heavy_regrown.length / 4;
    for (let frame = 0, e = 0; frame < frames; frame++) {
      while (e < shared && heavy_regrown[e] === frame) e++;
      this.heavyTotal[frame] = e;
    }

    this.eatenBy = new Uint16Array(frames * agents);
    this.eatenTotal = new Uint16Array(frames);
    this.alive = new Uint16Array(frames);
    this.mealFrames = Array.from({ length: agents }, () => []);
    const eaten = meals.length / 2;
    for (let frame = 0, m = 0; frame < frames; frame++) {
      const here = frame * agents;
      if (frame > 0) this.eatenBy.copyWithin(here, here - agents, here);
      for (; m < eaten && meals[m] === frame; m++) {
        const agent = meals[eaten + m];
        this.eatenBy[here + agent]++;
        this.mealFrames[agent].push(frame);
      }
      this.eatenTotal[frame] = m;
      for (let a = 0; a < agents; a++) if (this.energy(a, frame) > 0) this.alive[frame]++;
    }

    ({ table: this.receivers, total: this.giftsTotal } = targets(arrays.gifts, frames, agents));
    ({ table: this.victims, total: this.attacksTotal } = targets(arrays.attacks, frames, agents));
  }

  private blend(values: Numbers, row: number, time: number, range: number): number {
    const frame = Math.min(Math.floor(time), this.frames - 1);
    const now = values[row * this.frames + frame];
    if (frame + 1 >= this.frames || time === frame) return (now / FULL) * range;
    const change = around(now, values[row * this.frames + frame + 1]);
    return ((now + change * (time - frame)) / FULL) * range;
  }

  x = (agent: number, time: number) => this.blend(this.position, 2 * agent, time, this.size);
  y = (agent: number, time: number) => this.blend(this.position, 2 * agent + 1, time, this.size);
  angle = (agent: number, time: number) => this.blend(this.heading, agent, time, 2 * Math.PI);

  energy(agent: number, frame: number): number {
    return this.energies[agent * this.frames + frame] / 100;
  }

  eaten(agent: number, frame: number): number {
    return this.eatenBy[frame * this.agents + agent];
  }

  /** Whom the creature gave energy to in the step that led to this frame, or -1. */
  receiver(agent: number, frame: number): number {
    return this.receivers[frame * this.agents + agent];
  }

  /** Whom the creature attacked in the step that led to this frame, or -1. */
  victim(agent: number, frame: number): number {
    return this.victims[frame * this.agents + agent];
  }

  private place(places: Uint16Array, i: number): [number, number] {
    return [(places[i] / FULL) * this.size, (places[i + 1] / FULL) * this.size];
  }

  foodAt = (item: number, frame: number) => this.place(this.food, (frame * this.items + item) * 2);
  heavyAt = (item: number, frame: number) =>
    this.place(this.heavy, (frame * this.heavyItems + item) * 2);
}

export interface Thought {
  senses: Float32Array;
  neurons: Float32Array;
  /** Speed from 0 to 1, turn from -1 to 1 and, if possible, giving and attacking: yes when positive. */
  action: number[];
  /** Contribution of every connection: input by neuron, then neuron by output. */
  inward: Float32Array;
  outward: Float32Array;
}

/** What each creature sensed, and the networks that turned it into decisions. */
export class Mind {
  private readonly senses: Numbers;
  private readonly genomes: Numbers;
  private readonly frames: number;
  private readonly genes: number;

  constructor(
    arrays: Record<string, Numbers>,
    agents: number,
    readonly inputs: Inputs,
    readonly hidden: number,
  ) {
    this.senses = arrays.senses;
    this.genomes = arrays.genomes;
    this.frames = this.senses.length / agents / inputs.size;
    this.genes = this.genomes.length / agents;
  }

  /** The same computation as network_policy in src/evolab/brains.py. */
  think(agent: number, frame: number): Thought {
    const n = this.inputs.size;
    const h = this.hidden;
    const gene = (i: number) => this.genomes[agent * this.genes + i];
    const senses = Float32Array.from(
      { length: n },
      (_, i) => this.senses[(agent * n + i) * this.frames + frame] / 255,
    );
    const inward = new Float32Array(n * h);
    const neurons = new Float32Array(h);
    for (let j = 0; j < h; j++) {
      let sum = gene(n * h + j);
      for (let i = 0; i < n; i++) sum += inward[i * h + j] = senses[i] * gene(i * h + j);
      neurons[j] = Math.tanh(sum);
    }
    const second = (n + 1) * h;
    const m = this.inputs.outputs;
    const outward = new Float32Array(h * m);
    const action = Array.from({ length: m }, (_, k) => {
      let sum = gene(second + m * h + k);
      for (let j = 0; j < h; j++) sum += outward[j * m + k] = neurons[j] * gene(second + j * m + k);
      return Math.tanh(sum);
    });
    action[0] = (action[0] + 1) / 2;
    return { senses, neurons, action, inward, outward };
  }
}
