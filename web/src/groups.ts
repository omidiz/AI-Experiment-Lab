import "./fonts";
import { find } from "./dom";
import { play, report } from "./player";
import { loadStudy, oneDecimal, type Place, scale, studyChart, table } from "./study";

async function start() {
  const folder = "groups/";
  const index = await loadStudy(folder);
  const c = index.results.groups.conditions;
  const replay = (name: string) => index.replays.find((r) => r.condition === name)!;
  find("#generations").textContent = String(index.generations);
  find("#runs").textContent = String(c.valuable_seeing.values.length);

  const places: Place[] = [
    { at: 0, name: "blind", condition: c.valuable_blind, control: true },
    { at: 0.3, name: "seeing", condition: c.valuable_seeing },
    { at: 0.7, name: "blind", condition: c.worthless_blind, control: true },
    { at: 1, name: "seeing", condition: c.worthless_seeing },
  ];
  studyChart({
    host: "#distance-chart",
    places,
    groups: [{ at: 0.15, name: "Company pays" }, { at: 0.85, name: "Company is useless" }],
    plot: {
      ...scale(places),
      format: oneDecimal,
      formatTick: String,
      label: "Distance to the closest other creature. The numbers are in the table below.",
    },
  });
  table(
    "#distance-table",
    [
      ["Company pays, blind", c.valuable_blind],
      ["Company pays, seeing", c.valuable_seeing],
      ["Company is useless, blind", c.worthless_blind],
      ["Company is useless, seeing", c.worthless_seeing],
      ["Strangers, company pays, seeing", c.valuable_strangers],
      ["Strangers, company is useless, seeing", c.worthless_strangers],
    ],
    (value) => value.toFixed(2),
  );

  const titles: Record<string, string> = {
    valuable_blind: "Blind to others",
    valuable_seeing: "Seeing others",
  };
  await play({
    index,
    folder,
    left: replay("valuable_blind"),
    right: replay("valuable_seeing"),
    title: (shown) => titles[shown.condition],
    origin: (shown) => (shown.condition === "valuable_blind" ? "blind to others" : "seeing others"),
  });
}

start().catch(report);
