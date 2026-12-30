import "@fontsource/barlow/latin-400.css";
import "@fontsource/barlow/latin-500.css";
import "@fontsource/barlow-semi-condensed/latin-600.css";
import { Chart } from "./chart";
import { find, readColours } from "./dom";
import { Inspector } from "./inspector";
import { type Index, Mind, Motion, unpack } from "./replay";
import { Slide } from "./slide";

type Side = "left" | "right";

const problem = find<HTMLElement>("#problem");
const play = find<HTMLButtonElement>("#play");
const scrubber = find<HTMLInputElement>("#time");
const clock = find<HTMLOutputElement>("#clock");
const speed = find<HTMLSelectElement>("#speed");
const best = find<HTMLButtonElement>("#best");

function report(error: unknown) {
  console.error(error);
  problem.textContent = "The recording could not be loaded. Check the connection and reload the page.";
  problem.hidden = false;
}

async function get(file: string): Promise<Response> {
  const response = await fetch(`./data/${file}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response;
}

/** Load each generation once; forget failures so that they can be tried again. */
function remember<T>(load: (generation: number) => Promise<T>) {
  const known = new Map<number, Promise<T>>();
  return (generation: number) => {
    let value = known.get(generation);
    if (!value) {
      value = load(generation);
      value.catch(() => known.delete(generation));
      known.set(generation, value);
    }
    return value;
  };
}

async function start() {
  const index: Index = await (await get("index.json")).json();
  const { world, inputs, hidden } = index;
  const entry = (generation: number) => index.replays.find((r) => r.generation === generation)!;
  const loadMotion = remember(async (generation) => {
    const arrays = await unpack(await (await get(entry(generation).motion)).arrayBuffer());
    return new Motion(arrays, world.agents, world.food, world.size);
  });
  const loadMind = remember(async (generation) => {
    const arrays = await unpack(await (await get(entry(generation).mind)).arrayBuffer());
    return new Mind(arrays, world.agents, inputs, hidden);
  });

  let time = 0;
  let playing = false;
  let stale = true; // something changed, so draw at the next opportunity
  let colours = readColours();
  let chosen: { side: Side; agent: number } | null = null;
  let mind: Mind | undefined;
  const shown = { left: 0, right: index.replays[index.replays.length - 1].generation };

  const slide = (side: Side) =>
    new Slide(find(`.slide[data-side="${side}"]`), world.vision, (agent) => void inspect(side, agent));
  const slides = { left: slide("left"), right: slide("right") };
  const inspector = new Inspector(inputs, world.max_turn);
  const chart = new Chart(index, (generation) => void compare(generation));

  async function inspect(side: Side, agent: number) {
    chosen = { side, agent };
    mind = undefined;
    slides.left.selected = side === "left" ? agent : null;
    slides.right.selected = side === "right" ? agent : null;
    inspector.open(agent, shown[side]);
    stale = true;
    const request = chosen;
    try {
      const loaded = await loadMind(shown[side]);
      if (chosen === request) mind = loaded; // ignore it if another creature was chosen meanwhile
      stale = true;
    } catch (error) {
      report(error);
    }
  }

  async function compare(generation: number) {
    shown.right = generation;
    chart.select(generation);
    try {
      const motion = await loadMotion(generation);
      if (shown.right !== generation) return;
      slides.right.show(motion, generation);
      find("#lead-generations").textContent =
        generation === 1 ? "1 generation" : `${generation} generations`;
      problem.hidden = true;
      stale = true;
      if (chosen?.side === "right") await inspect("right", chosen.agent);
    } catch (error) {
      report(error);
    }
  }

  function setPlaying(value: boolean) {
    if (value && time >= world.steps) time = 0;
    playing = value;
    play.textContent = value ? "Pause" : "Play";
    stale = true;
  }

  let previous = 0;
  function tick(now: number) {
    const passed = Math.min(0.1, (now - previous) / 1000); // no leap after the tab was hidden
    previous = now;
    if (playing) {
      time = Math.min(world.steps, time + passed * Number(speed.value));
      stale = true;
      if (time >= world.steps) setPlaying(false);
    }
    if (stale) {
      stale = false;
      const frame = Math.floor(time);
      scrubber.value = String(frame);
      scrubber.setAttribute("aria-valuetext", `Step ${frame} of ${world.steps}`);
      clock.textContent = `Step ${frame}`;
      slides.left.draw(time, colours);
      slides.right.draw(time, colours);
      const motion = chosen && slides[chosen.side].motion;
      if (chosen && motion) inspector.draw(motion, mind, chosen.agent, frame, colours);
    }
    requestAnimationFrame(tick);
  }

  const { tested } = index;
  find("#tested").textContent =
    `Over all ${tested.worlds} of them and ${tested.runs} independent runs, creatures eat ` +
    `${tested.last_generation.toFixed(1)} pieces of food on average in the last generation and ` +
    `${tested.first_generation.toFixed(1)} in the first.`;
  scrubber.max = String(world.steps);
  play.addEventListener("click", () => setPlaying(!playing));
  scrubber.addEventListener("input", () => {
    time = Number(scrubber.value);
    stale = true;
  });
  best.addEventListener("click", () => {
    const motion = slides.right.motion!;
    const meals = motion.mealFrames.map((frames) => frames.length);
    void inspect("right", meals.indexOf(Math.max(...meals)));
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    colours = readColours();
    stale = true;
  });
  window.addEventListener("resize", () => (stale = true));

  const [left, right] = await Promise.all([loadMotion(shown.left), loadMotion(shown.right)]);
  slides.left.show(left, shown.left);
  if (!slides.right.motion) slides.right.show(right, shown.right);
  for (const control of [play, scrubber, best]) control.disabled = false;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) setPlaying(true);
  requestAnimationFrame(tick);
}

start().catch(report);
