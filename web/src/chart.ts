import { find, svg } from "./dom";
import type { ForagingIndex } from "./replay";

const HEIGHT = 260;
const MARGIN = { top: 14, right: 16, bottom: 12, left: 34 };
const TOP = 80; // food per creature at the top of the plot
const BASELINES: Record<string, string> = {
  greedy: "Hand-written: go to the closest food",
  straight: "Hand-written: straight ahead, blind",
};

/**
 * Learning curves of all runs. The generations that have a replay are radio buttons sitting on the
 * horizontal axis, which is logarithmic because progress is fastest at the start.
 */
export class Chart {
  private readonly host = find<HTMLElement>("#chart");
  private readonly runs: string[];
  private readonly last: number;
  private readonly tip = document.createElement("div");
  private selected: number;

  constructor(
    private readonly index: ForagingIndex,
    private readonly choose: (generation: number) => void,
  ) {
    this.runs = Object.keys(index.history);
    this.last = index.history[index.replayed_run].length;
    this.selected = this.last;
    this.tip.className = "tip";
    this.tip.hidden = true;
    new ResizeObserver(() => this.draw()).observe(this.host);
    this.table();
  }

  /** The final population was saved but never trained further, so its curve ends one step earlier. */
  private food = (run: string, generation: number) =>
    this.index.history[run][Math.min(generation, this.last - 1)];

  select(generation: number) {
    this.selected = generation;
    this.draw();
  }

  private draw() {
    const width = this.host.clientWidth;
    if (!width) return;
    const inner = width - MARGIN.left - MARGIN.right;
    const x = (g: number) => MARGIN.left + (Math.log1p(g) / Math.log1p(this.last)) * inner;
    const y = (food: number) => HEIGHT - MARGIN.bottom - (food / TOP) * (HEIGHT - MARGIN.top - MARGIN.bottom);
    const plot = svg("svg", { width, height: HEIGHT, role: "img" });
    plot.setAttribute(
      "aria-label",
      `Food eaten per creature against generation for ${this.runs.length} runs. The numbers are in the table below.`,
    );

    for (let food = 0; food <= TOP; food += 20) {
      plot.append(
        svg("line", { x1: MARGIN.left, x2: width - MARGIN.right, y1: y(food), y2: y(food), class: "grid" }),
        svg("text", { x: MARGIN.left - 8, y: y(food) + 4, class: "tick", "text-anchor": "end" }, String(food)),
      );
    }
    for (const [name, label] of Object.entries(BASELINES)) {
      const level = y(this.index.baselines[name]);
      plot.append(
        svg("line", { x1: MARGIN.left, x2: width - MARGIN.right, y1: level, y2: level, class: "baseline" }),
        svg("text", { x: width - MARGIN.right, y: level + 15, class: "note", "text-anchor": "end" }, label),
      );
    }
    const path = (run: string) =>
      this.index.history[run].map((food, g) => `${g ? "L" : "M"}${x(g).toFixed(1)},${y(food).toFixed(1)}`).join("");
    const shown = this.index.replayed_run;
    for (const run of this.runs.filter((r) => r !== shown)) plot.append(svg("path", { d: path(run), class: "run" }));
    plot.append(svg("path", { d: path(shown), class: "run shown" }));

    plot.append(
      svg("line", { x1: x(this.selected), x2: x(this.selected), y1: y(TOP), y2: HEIGHT, class: "chosen" }),
      svg("circle", { cx: x(this.selected), cy: y(this.food(shown, this.selected)), r: 5, class: "dot" }),
    );
    const cross = svg("line", { y1: y(TOP), y2: y(0), class: "cross", visibility: "hidden" });
    plot.append(cross);
    plot.addEventListener("pointermove", (event) => {
      const at = event.clientX - plot.getBoundingClientRect().left;
      const raw = Math.expm1(((at - MARGIN.left) / inner) * Math.log1p(this.last));
      const generation = Math.max(0, Math.min(this.last - 1, Math.round(raw)));
      const others = this.runs.filter((r) => r !== shown).map((r) => this.food(r, generation));
      cross.setAttribute("x1", String(x(generation)));
      cross.setAttribute("x2", String(x(generation)));
      cross.setAttribute("visibility", "visible");
      const value = document.createElement("strong");
      value.textContent = this.food(shown, generation).toFixed(1);
      const rest = others.length
        ? `Other runs ${Math.min(...others).toFixed(1)} to ${Math.max(...others).toFixed(1)}`
        : "";
      this.tip.replaceChildren(value, ` food, generation ${generation}`, document.createElement("br"), rest);
      this.tip.hidden = false;
      const half = this.tip.offsetWidth / 2;
      this.tip.style.left = `${Math.max(half, Math.min(width - half, x(generation)))}px`;
    });
    plot.addEventListener("pointerleave", () => {
      cross.setAttribute("visibility", "hidden");
      this.tip.hidden = true;
    });

    const focused = this.host.contains(document.activeElement);
    const axis = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = "Generation on the second slide";
    axis.append(legend);
    for (const { generation } of this.index.replays) {
      if (generation === 0) continue; // always on the first slide
      const label = document.createElement("label");
      label.style.left = `${x(generation)}px`;
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "generation";
      radio.value = String(generation);
      radio.checked = generation === this.selected;
      radio.addEventListener("change", () => this.choose(generation));
      label.append(radio, String(generation));
      axis.append(label);
    }
    const name = document.createElement("p");
    name.className = "axis-name";
    name.textContent = "Generation, on a logarithmic scale";
    this.host.replaceChildren(plot, this.tip, axis, name);
    if (focused) axis.querySelector<HTMLInputElement>("input:checked")?.focus();
  }

  private table() {
    const table = document.createElement("table");
    const row = (cells: string[], tag: "th" | "td") => {
      const tr = table.insertRow();
      cells.forEach((text, i) => {
        const cell = document.createElement(i === 0 ? "th" : tag);
        cell.textContent = text;
        tr.append(cell);
      });
    };
    row(["Generation", ...this.runs.map((r) => r.replace("seed-", "Run "))], "th");
    for (const { generation } of this.index.replays) {
      const g = Math.min(generation, this.last - 1);
      row([String(g), ...this.runs.map((r) => this.food(r, g).toFixed(1))], "td");
    }
    const { greedy, straight } = this.index.baselines;
    const note = document.createElement("p");
    note.textContent =
      `The highlighted line is ${this.index.replayed_run.replace("seed-", "run ")}, the one on the slides. ` +
      `In the test worlds, the hand-written behaviours reach ${greedy.toFixed(1)} (closest food) and ` +
      `${straight.toFixed(1)} (straight ahead).`;
    find("#table").replaceChildren(table, note);
  }
}
