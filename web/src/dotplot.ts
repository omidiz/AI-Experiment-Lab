import { svg } from "./dom";
import type { Condition } from "./replay";

const HEIGHT = 280;
const MARGIN = { top: 34, right: 24, bottom: 12, left: 44 };

export interface Column {
  /** Horizontal place, from 0 to 1. */
  at: number;
  condition: Condition;
  /** Drawn quietly, as something to compare with. */
  control?: boolean;
}

export interface Plot {
  columns: Column[];
  top: number;
  ticks: number[];
  format: (value: number) => string;
  formatTick: (value: number) => string;
  /** A vertical line with a note on each side. */
  divide?: { at: number; before: string; after: string };
  /** A horizontal band: what happens without selection. */
  band?: { condition: Condition; label: string };
  label: string;
}

/** One dot for every run, with the mean and its 95% interval beside them. Returns x in pixels. */
export function dotPlot(host: HTMLElement, plot: Plot, width: number): (at: number) => number {
  const inner = width - MARGIN.left - MARGIN.right;
  // Leave room for the dots of the outer columns.
  const x = (at: number) => MARGIN.left + 28 + at * (inner - 56);
  const y = (value: number) =>
    HEIGHT - MARGIN.bottom - (value / plot.top) * (HEIGHT - MARGIN.top - MARGIN.bottom);
  const root = svg("svg", { width, height: HEIGHT, role: "img", "aria-label": plot.label });
  const right = width - MARGIN.right;

  for (const tick of plot.ticks) {
    root.append(
      svg("line", { x1: MARGIN.left, x2: right, y1: y(tick), y2: y(tick), class: "grid" }),
      svg("text", { x: MARGIN.left - 8, y: y(tick) + 4, class: "tick", "text-anchor": "end" }, plot.formatTick(tick)),
    );
  }
  if (plot.band) {
    const [low, high] = plot.band.condition.interval_95;
    root.append(
      svg("rect", { x: MARGIN.left, width: right - MARGIN.left, y: y(high), height: y(low) - y(high), class: "band" }),
    );
  }
  if (plot.divide) {
    const at = x(plot.divide.at);
    root.append(
      svg("line", { x1: at, x2: at, y1: 2, y2: y(0), class: "divide" }),
      svg("text", { x: at - 8, y: 14, class: "note", "text-anchor": "end" }, plot.divide.before),
      svg("text", { x: at + 8, y: 14, class: "note" }, plot.divide.after),
    );
  }
  for (const { at, condition, control } of plot.columns) {
    const group = svg("g", { class: control ? "column control" : "column" });
    condition.values.forEach((value, i) => {
      // Spread the dots sideways by run number, the same way every time.
      const shift = (((i * 7) % condition.values.length) / condition.values.length - 0.5) * 22 - 6;
      const dot = svg("circle", { cx: x(at) + shift, cy: y(value), r: 3.5, class: "run-dot" });
      dot.append(svg("title", {}, `Run ${condition.seeds[i]}: ${plot.format(value)}`));
      group.append(dot);
    });
    const mean = condition.values.reduce((a, b) => a + b, 0) / condition.values.length;
    const [low, high] = condition.interval_95;
    const beside = x(at) + 14;
    group.append(
      svg("line", { x1: beside, x2: beside, y1: y(low), y2: y(high), class: "interval" }),
      svg("line", { x1: beside - 5, x2: beside + 5, y1: y(mean), y2: y(mean), class: "mean" }),
      svg("text", { x: beside, y: y(high) - 7, class: "value", "text-anchor": "middle" }, plot.format(mean)),
    );
    root.append(group);
  }
  if (plot.band) {
    const [, high] = plot.band.condition.interval_95;
    root.append(svg("text", { x: right, y: y(high) - 6, class: "note", "text-anchor": "end" }, plot.band.label));
  }
  host.append(root);
  return x;
}

/** The same numbers as text. */
export function resultTable(rows: [string, Condition][], format: (value: number) => string): HTMLTableElement {
  const table = document.createElement("table");
  const add = (cells: string[], tag: "th" | "td") => {
    const row = table.insertRow();
    cells.forEach((text, i) => {
      const cell = document.createElement(i === 0 ? "th" : tag);
      cell.textContent = text;
      row.append(cell);
    });
  };
  add(["", "Mean", "95% interval", "Lowest run", "Highest run"], "th");
  for (const [name, { values, interval_95 }] of rows) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const [low, high] = interval_95;
    add(
      [name, format(mean), `${format(low)} to ${format(high)}`, format(Math.min(...values)), format(Math.max(...values))],
      "td",
    );
  }
  return table;
}
