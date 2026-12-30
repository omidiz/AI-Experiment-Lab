import "./fonts";
import { find } from "./dom";
import { type Column, dotPlot, resultTable } from "./dotplot";
import { get, play, report } from "./player";
import type { CooperationIndex, FamilyReplay } from "./replay";

const percent = (value: number) => `${Math.round(value * 100)}%`;
const finePercent = (value: number) => `${(value * 100).toFixed(1)}%`;
const oneDecimal = (value: number) => value.toFixed(1);
const familyName = (size: number) => (size === 1 ? "Strangers" : `Families of ${size}`);

/** Draw now and whenever the width changes. */
function responsive(host: HTMLElement, draw: (width: number) => void) {
  new ResizeObserver(() => host.clientWidth && draw(host.clientWidth)).observe(host);
}

/** Giving against relatedness. The family sizes on the axis choose what the second slide shows. */
class GivingChart {
  private readonly host = find<HTMLElement>("#giving-chart");
  private width = 0;

  constructor(
    private readonly index: CooperationIndex,
    private selected: FamilyReplay,
    private readonly choose: (replay: FamilyReplay) => void,
  ) {
    responsive(this.host, (width) => {
      this.width = width;
      this.draw();
    });
  }

  select(replay: FamilyReplay) {
    this.selected = replay;
    this.draw();
  }

  private draw() {
    if (!this.width) return;
    const { conditions } = this.index.giving;
    const focused = this.host.contains(document.activeElement);
    this.host.replaceChildren();
    const x = dotPlot(
      this.host,
      {
        columns: this.index.replays.map(({ condition }) => ({
          at: conditions[condition].relatedness,
          condition: conditions[condition],
        })),
        top: 1,
        ticks: [0, 0.25, 0.5, 0.75, 1],
        format: percent,
        formatTick: percent,
        divide: { at: 1 / 3, before: "Giving should die out", after: "Giving should spread" },
        band: { condition: conditions.inert, label: "Gifts without effect" },
        label: "Share of chances to give that were used, against relatedness. The numbers are in the table below.",
      },
      this.width,
    );
    const axis = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = "Family size on the second slide";
    axis.append(legend);
    for (const replay of this.index.replays) {
      const label = document.createElement("label");
      label.style.left = `${x(conditions[replay.condition].relatedness)}px`;
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "family";
      radio.checked = replay === this.selected;
      radio.addEventListener("change", () => this.choose(replay));
      label.append(radio, String(replay.family));
      axis.append(label);
    }
    const name = document.createElement("p");
    name.className = "axis-name";
    name.textContent = "Family size, placed by how related two companions are on average";
    this.host.append(axis, name);
    if (focused) axis.querySelector<HTMLInputElement>("input:checked")?.focus();
  }
}

function heavyChart(index: CooperationIndex) {
  const c = index.heavy.conditions;
  const names: [string, string, Column][] = [
    ["Strangers, worthless", "worth 0", { at: 0, condition: c.strangers_worthless, control: true }],
    ["Strangers, valuable", "worth 4", { at: 0.3, condition: c.strangers }],
    ["Clones, worthless", "worth 0", { at: 0.7, condition: c.clones_worthless, control: true }],
    ["Clones, valuable", "worth 4", { at: 1, condition: c.clones }],
  ];
  const host = find<HTMLElement>("#heavy-chart");
  const highest = Math.max(...names.flatMap(([, , column]) => column.condition.values));
  const step = highest > 40 ? 20 : highest > 20 ? 10 : highest > 8 ? 5 : 2;
  const top = Math.ceil(highest / step) * step;
  responsive(host, (width) => {
    host.replaceChildren();
    const x = dotPlot(
      host,
      {
        columns: names.map(([, , column]) => column),
        top,
        ticks: Array.from({ length: top / step + 1 }, (_, i) => i * step),
        format: oneDecimal,
        formatTick: String,
        label: "Heavy food eaten per world. The numbers are in the table below.",
      },
      width,
    );
    const axis = document.createElement("div");
    axis.className = "columns";
    const place = (at: number, text: string, line: number) => {
      const span = document.createElement("span");
      span.style.left = `${x(at)}px`;
      span.style.top = `${line * 1.25}em`;
      span.textContent = text;
      axis.append(span);
    };
    for (const [, text, { at }] of names) place(at, text, 0);
    place(0.15, "Strangers", 1);
    place(0.85, "Clones", 1);
    host.append(axis);
  });
  find("#heavy-table").replaceChildren(
    resultTable(names.map(([name, , { condition }]) => [name, condition]), oneDecimal),
  );
}

async function start() {
  const folder = "cooperation/";
  const index: CooperationIndex = await (await get(`${folder}index.json`)).json();
  const { replays, giving } = index;
  find("#generations").textContent = String(index.generations);
  find("#runs").textContent = String(giving.conditions.inert.values.length);
  find("#giving-table").replaceChildren(
    resultTable(
      [
        ["Gifts without effect", giving.conditions.inert],
        ...replays.map((r) => [familyName(r.family), giving.conditions[r.condition]] as [string, typeof giving.conditions.inert]),
      ],
      finePercent,
    ),
  );
  heavyChart(index);

  const last = replays[replays.length - 1];
  const chart = new GivingChart(index, last, (replay) => {
    chart.select(replay);
    find("#lead-family").textContent = replay.family === 1 ? "groups of strangers too, not families" : `families of ${replay.family}`;
    void ready.then((show) => show(replay));
  });
  const ready = play({
    index,
    folder,
    left: replays.find((r) => r.family === 1)!,
    right: last,
    title: (replay) => familyName(replay.family),
    origin: (replay) => (replay.family === 1 ? "among strangers" : `in families of ${replay.family}`),
  });
  await ready;
}

start().catch(report);
