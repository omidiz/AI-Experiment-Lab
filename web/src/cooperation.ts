import "./fonts";
import { find } from "./dom";
import { play, report } from "./player";
import type { StudyReplay } from "./replay";
import { finePercent, loadStudy, oneDecimal, percent, type Place, scale, studyChart, table } from "./study";

const familyName = (size: number) => (size === 1 ? "Strangers" : `Families of ${size}`);

async function start() {
  const folder = "cooperation/";
  const index = await loadStudy(folder);
  const { replays } = index;
  const giving = index.results.giving.conditions;
  const heavy = index.results.heavy.conditions;
  find("#generations").textContent = String(index.generations);
  find("#runs").textContent = String(giving.inert.values.length);

  const last = replays[replays.length - 1];
  const choose = (replay: StudyReplay) => {
    find("#lead-family").textContent =
      replay.family === 1 ? "groups of strangers too, not families" : `families of ${replay.family}`;
    void ready.then((show) => show(replay));
  };
  studyChart({
    host: "#giving-chart",
    places: replays.map((replay) => {
      const condition = giving[replay.condition];
      return { at: condition.relatedness, condition, name: String(replay.family), replay };
    }),
    axisName: "Family size, placed by how related two companions are on average",
    plot: {
      top: 1,
      ticks: [0, 0.25, 0.5, 0.75, 1],
      format: percent,
      formatTick: percent,
      divide: { at: 1 / 3, before: "Giving should die out", after: "Giving should spread" },
      band: { condition: giving.inert, label: "Gifts without effect" },
      label: "Share of chances to give that were used, against relatedness. The numbers are in the table below.",
    },
    choice: { legend: "Family size on the second slide", selected: last, choose },
  });
  table(
    "#giving-table",
    [
      ["Gifts without effect", giving.inert],
      ...replays.map((r) => [familyName(r.family), giving[r.condition]] as [string, typeof giving.inert]),
    ],
    finePercent,
  );

  const places: Place[] = [
    { at: 0, name: "worth 0", condition: heavy.strangers_worthless, control: true },
    { at: 0.3, name: "worth 4", condition: heavy.strangers },
    { at: 0.7, name: "worth 0", condition: heavy.clones_worthless, control: true },
    { at: 1, name: "worth 4", condition: heavy.clones },
  ];
  studyChart({
    host: "#heavy-chart",
    places,
    groups: [{ at: 0.15, name: "Strangers" }, { at: 0.85, name: "Clones" }],
    plot: {
      ...scale(places),
      format: oneDecimal,
      formatTick: String,
      label: "Heavy food eaten per world. The numbers are in the table below.",
    },
  });
  table(
    "#heavy-table",
    [
      ["Strangers, worthless", heavy.strangers_worthless],
      ["Strangers, valuable", heavy.strangers],
      ["Clones, worthless", heavy.clones_worthless],
      ["Clones, valuable", heavy.clones],
    ],
    oneDecimal,
  );

  const ready = play({
    index,
    folder,
    families: true,
    left: replays.find((r) => r.family === 1)!,
    right: last,
    title: (replay) => familyName(replay.family),
    origin: (replay) => (replay.family === 1 ? "among strangers" : `in families of ${replay.family}`),
  });
  await ready;
}

start().catch(report);
