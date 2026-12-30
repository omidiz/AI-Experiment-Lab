import { type Colours, find, prepare } from "./dom";
import type { Motion } from "./replay";

const TAIL = 16; // steps of history drawn behind a creature
const GULP = 10; // steps for which a meal stays visible

const bodyRadius = (energy: number) => 1.1 + 0.25 * Math.sqrt(energy); // in world units

/** Outline of a line that narrows from ``width`` on each side at its start to a point. */
function taper(points: [number, number][], width: number): Path2D {
  const sides: [string[], string[]] = [[], []];
  points.forEach(([x, y], i) => {
    const [ax, ay] = points[Math.max(0, i - 1)];
    const [bx, by] = points[Math.min(points.length - 1, i + 1)];
    const length = Math.hypot(bx - ax, by - ay) || 1;
    const half = width * (1 - i / (points.length - 1));
    const [nx, ny] = [(-(by - ay) / length) * half, ((bx - ax) / length) * half];
    sides[0].push(`${x + nx},${y + ny}`);
    sides[1].unshift(`${x - nx},${y - ny}`);
  });
  return new Path2D(`M${[...sides[0], ...sides[1]].join("L")}Z`);
}

/** One world: its label, its picture and choosing a creature in it. */
export class Slide {
  motion?: Motion;
  selected: number | null = null;
  private time = 0;
  private readonly canvas: HTMLCanvasElement;
  private readonly title: HTMLElement;
  private readonly stat: (name: string) => HTMLElement;

  constructor(
    root: HTMLElement,
    private readonly vision: number,
    private readonly choose: (agent: number) => void,
  ) {
    this.canvas = find("canvas", root);
    this.title = find("h2", root);
    this.stat = (name) => find(`[data-stat="${name}"]`, root);
    this.canvas.addEventListener("click", (event) => this.pick(event));
    this.canvas.addEventListener("keydown", (event) => this.step(event));
  }

  show(motion: Motion, generation: number) {
    this.motion = motion;
    this.title.textContent = `Generation ${generation}`;
    this.stat("agents").textContent = String(motion.agents);
    this.canvas.setAttribute("role", "application");
    this.canvas.setAttribute(
      "aria-label",
      `World of generation ${generation}. Press the arrow keys to choose a creature.`,
    );
  }

  private pick(event: MouseEvent) {
    if (!this.motion) return;
    const box = this.canvas.getBoundingClientRect();
    const { size, agents } = this.motion;
    const x = ((event.clientX - box.left) / box.width) * size;
    const y = ((event.clientY - box.top) / box.height) * size;
    const wrap = (d: number) => d - size * Math.round(d / size);
    let best = -1;
    let closest = Math.max(5, (24 / box.width) * size); // a comfortable target on small screens
    for (let a = 0; a < agents; a++) {
      const dx = wrap(this.motion.x(a, this.time) - x);
      const dy = wrap(this.motion.y(a, this.time) - y);
      const distance = Math.hypot(dx, dy);
      if (distance < closest) [best, closest] = [a, distance];
    }
    if (best >= 0) this.choose(best);
  }

  private step(event: KeyboardEvent) {
    if (!this.motion) return;
    const change = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!change) return;
    event.preventDefault();
    const { agents } = this.motion;
    const from = this.selected ?? (change > 0 ? -1 : 0);
    this.choose((from + change + agents) % agents);
  }

  draw(time: number, colours: Colours) {
    const motion = this.motion;
    if (!motion) return;
    this.time = time;
    const frame = Math.floor(time);
    this.stat("eaten").textContent = String(motion.eatenTotal[frame]);
    this.stat("alive").textContent = String(motion.alive[frame]);

    const { context: c, width } = prepare(this.canvas);
    const scale = width / motion.size;
    c.scale(scale, scale); // from here on, lengths are world units

    c.fillStyle = colours.food;
    for (let item = 0; item < motion.items; item++) {
      const [x, y] = motion.foodAt(item, frame);
      this.everywhere(x, y, 1, (px, py) => {
        c.beginPath(); // a diamond, so that shape as well as colour tells food from creatures
        c.moveTo(px, py - 1);
        c.lineTo(px + 0.8, py);
        c.lineTo(px, py + 1);
        c.lineTo(px - 0.8, py);
        c.fill();
      });
    }
    for (let agent = 0; agent < motion.agents; agent++) {
      if (agent !== this.selected) this.creature(c, agent, time, colours);
    }
    if (this.selected !== null) this.creature(c, this.selected, time, colours); // on top
  }

  /** Draw again on the opposite side when something overlaps an edge, since the edges are joined. */
  private everywhere(x: number, y: number, reach: number, draw: (x: number, y: number) => void) {
    const size = this.motion!.size;
    for (const dx of [-size, 0, size]) {
      if (x + dx < -reach || x + dx > size + reach) continue;
      for (const dy of [-size, 0, size]) {
        if (y + dy >= -reach && y + dy <= size + reach) draw(x + dx, y + dy);
      }
    }
  }

  private creature(c: CanvasRenderingContext2D, agent: number, time: number, colours: Colours) {
    const motion = this.motion!;
    const frame = Math.floor(time);
    const energy = motion.energy(agent, frame);
    const x = motion.x(agent, time);
    const y = motion.y(agent, time);
    const angle = motion.angle(agent, time);
    const radius = bodyRadius(energy);
    const alive = energy > 0;
    const wrap = (d: number) => d - motion.size * Math.round(d / motion.size);

    const tail: [number, number][] = [[0, 0]];
    if (alive) {
      for (let t = time - 2; t > Math.max(0, time - TAIL); t -= 2) {
        const [lx, ly] = tail[tail.length - 1];
        tail.push([
          lx + wrap(motion.x(agent, t) - x - lx),
          ly + wrap(motion.y(agent, t) - y - ly),
        ]);
      }
    }
    const meal = motion.mealFrames[agent].findLast((f) => f <= frame);
    const reach = agent === this.selected ? this.vision : TAIL;

    this.everywhere(x, y, reach, (px, py) => {
      c.save();
      c.translate(px, py);
      c.lineCap = "round";
      if (agent === this.selected) {
        c.globalAlpha = 0.08;
        c.fillStyle = colours.ink;
        c.beginPath();
        c.arc(0, 0, this.vision, 0, 7);
        c.fill();
        c.globalAlpha = 1;
        c.strokeStyle = colours.ink;
        c.lineWidth = 0.4;
        c.beginPath();
        c.arc(0, 0, radius + 1.4, 0, 7);
        c.stroke();
      }
      if (tail.length > 2) {
        c.globalAlpha = 0.4;
        c.fillStyle = colours.creature;
        c.fill(taper(tail, radius * 0.4));
      }
      c.rotate(angle);
      c.beginPath();
      c.ellipse(0, 0, radius * 1.2, radius * 0.9, 0, 0, 7);
      if (alive) {
        c.globalAlpha = 0.85;
        c.fillStyle = colours.creature;
        c.fill();
        c.globalAlpha = 1;
        c.fillStyle = colours.nucleus;
        c.beginPath();
        c.arc(radius * 0.45, 0, radius * 0.32, 0, 7);
        c.fill();
      } else {
        c.globalAlpha = 0.7;
        c.strokeStyle = colours.muted;
        c.lineWidth = 0.25;
        c.stroke();
      }
      if (meal !== undefined && time - meal < GULP) {
        const age = (time - meal) / GULP;
        c.globalAlpha = 1 - age;
        c.strokeStyle = colours.food;
        c.lineWidth = 0.35;
        c.beginPath();
        c.arc(0, 0, radius + 0.4 + 2 * age, 0, 7);
        c.stroke();
      }
      c.restore();
    });
  }
}
