import { type Colours, find, prepare, svg } from "./dom";
import type { Inputs, Mind, Motion, Thought } from "./replay";

const RADIUS = 100;
const STRONGEST = 40; // connections drawn per layer

/** Shows the senses, the network and the decision of one creature. */
export class Inspector {
  private readonly title = find<HTMLElement>("#inspector-title");
  private readonly state = find<HTMLElement>("#inspector-state");
  private readonly network = find<HTMLCanvasElement>("#network");
  private readonly food: SVGPathElement[] = [];
  private readonly others: SVGPathElement[] = [];
  private readonly heavy: SVGPathElement[] = [];

  constructor(
    private readonly inputs: Inputs,
    private readonly maxTurn: number,
  ) {
    const senses = find<SVGSVGElement>("#senses");
    senses.setAttribute("aria-label", "Closest food and creatures in eight directions");
    for (const r of [RADIUS, RADIUS / 2]) senses.append(svg("circle", { r, class: "ring" }));
    for (let k = 0; k < inputs.sectors; k++) {
      const a = ((k + 0.5) / inputs.sectors) * 2 * Math.PI;
      senses.append(svg("line", { x2: RADIUS * Math.sin(a), y2: -RADIUS * Math.cos(a), class: "ring" }));
    }
    const kinds = [[this.others, "creature"], [this.heavy, "heavy"], [this.food, "food"]] as const;
    for (const [list, name] of kinds) {
      for (let k = 0; k < inputs.sectors; k++) list.push(svg("path", { class: `arc ${name}` }));
      senses.append(...list);
    }
    senses.append(svg("path", { d: "M0,-9 L6,7 L-6,7 Z", class: "self" }));
  }

  open(agent: number, origin: string) {
    this.title.textContent = `Creature ${agent + 1} ${origin}`;
    find<HTMLElement>("#inspector-empty").hidden = true;
    find<HTMLElement>("#inspector-body").hidden = false;
  }

  draw(motion: Motion, mind: Mind | undefined, agent: number, frame: number, colours: Colours) {
    const energy = motion.energy(agent, frame);
    const alive = energy > 0;
    const eaten = motion.eaten(agent, frame);
    this.state.textContent = alive
      ? `Has eaten ${eaten} and holds ${energy.toFixed(1)} energy.`
      : `Died after eating ${eaten}.`;
    if (!mind) return;
    const thought = mind.think(agent, frame);
    for (let k = 0; k < this.inputs.sectors; k++) {
      this.arc(this.food[k], k, thought.senses[this.inputs.food + k]);
      this.arc(this.others[k], k, thought.senses[this.inputs.others + k]);
      const { heavy } = this.inputs;
      this.arc(this.heavy[k], k, heavy === null ? 0 : thought.senses[heavy + k]);
    }
    this.wiring(thought, alive, colours);
    const [speed, turn] = thought.action;
    const degrees = Math.round((Math.abs(turn) * this.maxTurn * 180) / Math.PI);
    find("#thrust").textContent = alive ? `${Math.round(speed * 100)}%` : "None";
    find("#turn").textContent = !alive
      ? "None"
      : degrees === 0
        ? "Straight on"
        : `${degrees}° ${turn > 0 ? "right" : "left"}`;
    for (const choice of ["give", "attack"] as const) {
      const output = this.inputs[choice];
      if (output === null) continue;
      find(`#${choice}`).textContent = alive && thought.action[output] > 0 ? "Yes, if near" : "No";
    }
  }

  /** The creature knows only direction and distance, so mark the whole sector at that distance. */
  private arc(path: SVGPathElement, sector: number, proximity: number) {
    path.toggleAttribute("hidden", proximity === 0);
    path.style.display = proximity === 0 ? "none" : "";
    if (proximity === 0) return;
    const r = Math.max(12, (1 - proximity) * RADIUS);
    const half = (Math.PI / this.inputs.sectors) * 0.86;
    const middle = (sector / this.inputs.sectors) * 2 * Math.PI;
    const point = (a: number) => `${(r * Math.sin(a)).toFixed(1)},${(-r * Math.cos(a)).toFixed(1)}`;
    path.setAttribute("d", `M${point(middle - half)} A${r},${r} 0 0 1 ${point(middle + half)}`);
  }

  private wiring({ senses, neurons, action, inward, outward }: Thought, alive: boolean, colours: Colours) {
    const { context: c, width, height } = prepare(this.network);
    const { inputs } = this;
    const [left, middle, right] = [62, width * 0.56, width - 52];
    // Leave gaps between the groups: food, others, own body, heavy food.
    const starts = [inputs.others, inputs.energy, inputs.heavy ?? inputs.size];
    const rows = inputs.size + (inputs.heavy === null ? 2 : 3);
    const inputY = (i: number) => ((i + 0.5 + starts.filter((s) => i >= s).length) / rows) * height;
    const neuronY = (j: number) => ((j + 0.5) / neurons.length) * height;
    const outputY = (k: number) => (height * (k + 1)) / (action.length + 1);

    const connect = (
      values: Float32Array,
      targets: number,
      from: (i: number) => [number, number],
      to: (j: number) => [number, number],
    ) => {
      const order = [...values.keys()].sort((a, b) => Math.abs(values[b]) - Math.abs(values[a]));
      for (const i of order.slice(0, STRONGEST).reverse()) {
        const strength = Math.min(1, Math.abs(values[i]));
        if (strength < 0.02) continue;
        c.globalAlpha = 0.15 + 0.75 * strength;
        c.strokeStyle = values[i] > 0 ? colours.push : colours.pull;
        c.lineWidth = 0.5 + 2 * strength;
        c.beginPath();
        c.moveTo(...from(Math.floor(i / targets)));
        c.lineTo(...to(i % targets));
        c.stroke();
      }
    };
    if (alive) {
      connect(inward, neurons.length, (i) => [left, inputY(i)], (j) => [middle, neuronY(j)]);
      connect(outward, action.length, (j) => [middle, neuronY(j)], (k) => [right, outputY(k)]);
    }

    const node = (x: number, y: number, value: number, colour: string) => {
      c.globalAlpha = 1;
      c.fillStyle = colours.field;
      c.strokeStyle = colours.muted;
      c.lineWidth = 1;
      c.beginPath();
      c.arc(x, y, 4.5, 0, 7);
      c.fill();
      c.stroke();
      if (!alive) return;
      c.globalAlpha = Math.min(1, Math.abs(value));
      c.fillStyle = colour;
      c.fill();
    };
    const sign = (value: number) => (value > 0 ? colours.push : colours.pull);
    senses.forEach((value, i) => {
      const food = i < inputs.others || (inputs.heavy !== null && i >= inputs.heavy);
      const colour = food ? colours.food : i < inputs.energy ? colours.creature : colours.ink;
      node(left, inputY(i), value, colour);
    });
    neurons.forEach((value, j) => node(middle, neuronY(j), value, sign(value)));
    node(right, outputY(0), action[0], colours.push);
    for (let k = 1; k < action.length; k++) node(right, outputY(k), action[k], sign(action[k]));

    c.globalAlpha = 1;
    c.fillStyle = colours.muted;
    c.font = "500 12px Barlow, sans-serif";
    c.textBaseline = "middle";
    c.textAlign = "right";
    c.fillText("Food", left - 12, (inputY(inputs.food) + inputY(inputs.others - 1)) / 2);
    c.fillText("Others", left - 12, (inputY(inputs.others) + inputY(inputs.energy - 1)) / 2);
    c.fillText("Energy", left - 12, inputY(inputs.energy));
    c.fillText("Speed", left - 12, inputY(inputs.speed));
    if (inputs.heavy !== null) {
      c.fillText("Heavy", left - 12, (inputY(inputs.heavy) + inputY(inputs.size - 1)) / 2);
    }
    c.textAlign = "left";
    const names = ["Speed", "Turn"];
    if (inputs.give !== null) names[inputs.give] = "Give";
    if (inputs.attack !== null) names[inputs.attack] = "Attack";
    names.forEach((name, k) => c.fillText(name, right + 11, outputY(k)));
  }
}
