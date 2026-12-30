import "./fonts";
import { find } from "./dom";
import { play, report } from "./player";
import type { StudyReplay } from "./replay";
import { finePercent, loadStudy, percent, studyChart, table } from "./study";

const titles: Record<string, string> = {
  scarce: "Little food",
  medium: "Some food",
  plenty: "Plenty of food",
  scarce_clones: "Little food, clones",
};

async function start() {
  const folder = "competition/";
  const index = await loadStudy(folder);
  const c = index.results.competition.conditions;
  const replay = (name: string) => index.replays.find((r) => r.condition === name)!;
  find("#generations").textContent = String(index.generations);
  find("#runs").textContent = String(c.scarce.values.length);

  const choose = (chosen: StudyReplay) => void ready.then((show) => show(chosen));
  studyChart({
    host: "#attack-chart",
    places: [
      { at: 0, name: "inert", condition: c.scarce_inert, control: true },
      { at: 0.19, name: "real", condition: c.scarce },
      { at: 0.38, name: "clones", condition: c.scarce_clones, replay: replay("scarce_clones") },
      { at: 0.6, name: "real", condition: c.medium, replay: replay("medium") },
      { at: 0.81, name: "inert", condition: c.plenty_inert, control: true },
      { at: 1, name: "real", condition: c.plenty, replay: replay("plenty") },
    ],
    groups: [{ at: 0.19, name: "3 food" }, { at: 0.6, name: "10 food" }, { at: 0.905, name: "30 food" }],
    plot: {
      top: 1,
      ticks: [0, 0.25, 0.5, 0.75, 1],
      format: percent,
      formatTick: percent,
      label: "Share of chances to attack that were used. The numbers are in the table below.",
    },
    choice: { legend: "World on the second slide", selected: replay("plenty"), choose },
  });
  table(
    "#attack-table",
    [
      ["3 food, inert attacks", c.scarce_inert],
      ["3 food", c.scarce],
      ["3 food, clones", c.scarce_clones],
      ["10 food", c.medium],
      ["30 food, inert attacks", c.plenty_inert],
      ["30 food", c.plenty],
    ],
    finePercent,
  );

  const ready = play({
    index,
    folder,
    left: replay("scarce"),
    right: replay("plenty"),
    title: (shown) => titles[shown.condition],
    origin: (shown) => `with ${titles[shown.condition].toLowerCase()}`,
  });
  await ready;
}

start().catch(report);
