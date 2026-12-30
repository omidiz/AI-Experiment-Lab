import "./fonts";
import { Chart } from "./chart";
import { find } from "./dom";
import { get, play, report } from "./player";
import type { ForagingIndex } from "./replay";

async function start() {
  const index: ForagingIndex = await (await get("index.json")).json();
  const { tested, replays } = index;
  find("#tested").textContent =
    `Over all ${tested.worlds} of them and ${tested.runs} independent runs, creatures eat ` +
    `${tested.last_generation.toFixed(1)} pieces of food on average in the last generation and ` +
    `${tested.first_generation.toFixed(1)} in the first.`;

  const last = replays[replays.length - 1];
  const chart = new Chart(index, (generation) => {
    const replay = replays.find((r) => r.generation === generation)!;
    chart.select(generation);
    find("#lead-generations").textContent = generation === 1 ? "1 generation" : `${generation} generations`;
    void ready.then((show) => show(replay));
  });
  const ready = play({
    index,
    folder: "",
    left: replays[0],
    right: last,
    title: (replay) => `Generation ${replay.generation}`,
    origin: (replay) => `of generation ${replay.generation}`,
  });
  await ready;
}

start().catch(report);
