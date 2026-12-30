// What the pages about a study have in common.
import { find } from "./dom";
import { type Column, dotPlot, type Plot, resultTable } from "./dotplot";
import { get } from "./player";
import type { Condition, StudyIndex, StudyReplay } from "./replay";

export const percent = (value: number) => `${Math.round(value * 100)}%`;
export const finePercent = (value: number) => `${(value * 100).toFixed(1)}%`;
export const oneDecimal = (value: number) => value.toFixed(1);

export async function loadStudy(folder: string): Promise<StudyIndex> {
  return (await get(`${folder}index.json`)).json();
}

export interface Place extends Column {
  /** Under the column. */
  name: string;
  /** Makes the column a choice for the second slide. */
  replay?: StudyReplay;
}

export interface Chart {
  host: string;
  places: Place[];
  /** Names under several columns. */
  groups?: { at: number; name: string }[];
  /** What the axis as a whole shows. */
  axisName?: string;
  plot: Omit<Plot, "columns">;
  choice?: { legend: string; selected: StudyReplay; choose: (replay: StudyReplay) => void };
}

/** A dot plot that follows the width of the page, with the columns named or chosen underneath. */
export function studyChart(chart: Chart) {
  const host = find<HTMLElement>(chart.host);
  const { choice } = chart;

  function axis(x: (at: number) => number) {
    const selectable = choice && chart.places.some((p) => p.replay);
    const element = document.createElement(selectable ? "fieldset" : "div");
    element.className = selectable ? "columns choices" : "columns";
    if (selectable) {
      const legend = document.createElement("legend");
      legend.textContent = choice.legend;
      element.append(legend);
    }
    const place = (child: HTMLElement, at: number) => {
      child.style.left = `${x(at)}px`;
      element.append(child);
    };
    for (const { at, name, replay } of chart.places) {
      if (choice && replay) {
        const label = document.createElement("label");
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = `${element.className}-${chart.host}`;
        radio.checked = replay === choice.selected;
        radio.addEventListener("change", () => {
          choice.selected = replay;
          choice.choose(replay);
        });
        label.append(radio, name);
        place(label, at);
      } else {
        const span = document.createElement("span");
        span.textContent = name;
        place(span, at);
      }
    }
    for (const { at, name } of chart.groups ?? []) {
      const span = document.createElement("span");
      span.className = "group";
      span.textContent = name;
      place(span, at);
    }
    host.append(element);
    if (chart.axisName) {
      const name = document.createElement("p");
      name.className = "axis-name";
      name.textContent = chart.axisName;
      host.append(name);
    }
  }

  new ResizeObserver(() => {
    if (!host.clientWidth) return;
    const focused = host.contains(document.activeElement);
    host.replaceChildren();
    axis(dotPlot(host, { ...chart.plot, columns: chart.places }, host.clientWidth));
    if (focused) host.querySelector<HTMLInputElement>("input:checked")?.focus();
  }).observe(host);
}

/** Round numbers from 0 to at least the highest run. */
export function scale(places: Place[]) {
  const highest = Math.max(...places.flatMap(({ condition }) => condition.values));
  const step = highest > 40 ? 20 : highest > 20 ? 10 : highest > 8 ? 5 : 2;
  const top = Math.ceil(highest / step) * step;
  return { top, ticks: Array.from({ length: top / step + 1 }, (_, i) => i * step) };
}

export function table(host: string, rows: [string, Condition][], format: (value: number) => string) {
  find(host).replaceChildren(resultTable(rows, format));
}
