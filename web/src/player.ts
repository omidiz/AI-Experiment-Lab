import { find, readColours } from "./dom";
import { Inspector } from "./inspector";
import { type BaseIndex, type BaseReplay, Mind, Motion, unpack } from "./replay";
import { Slide } from "./slide";

type Side = "left" | "right";

const problem = find<HTMLElement>("#problem");

export function report(error: unknown) {
  console.error(error);
  problem.textContent = "The recording could not be loaded. Check the connection and reload the page.";
  problem.hidden = false;
}

export async function get(file: string): Promise<Response> {
  const response = await fetch(`./data/${file}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response;
}

/** Load each file once; forget failures so that they can be tried again. */
function remember<T>(load: (file: string) => Promise<T>) {
  const known = new Map<string, Promise<T>>();
  return (file: string) => {
    let value = known.get(file);
    if (!value) {
      value = load(file);
      value.catch(() => known.delete(file));
      known.set(file, value);
    }
    return value;
  };
}

export interface Page<R extends BaseReplay> {
  index: BaseIndex;
  folder: string;
  left: R;
  right: R;
  /** Heading of a slide. */
  title: (replay: R) => string;
  /** Completes "Creature 5 ...". */
  origin: (replay: R) => string;
  /** Mark the family of the selected creature. */
  families?: boolean;
}

/**
 * Two slides on a common clock, with the inspector below. Returns a function that puts another
 * recording on the second slide.
 */
export async function play<R extends BaseReplay>(page: Page<R>): Promise<(replay: R) => Promise<void>> {
  const { world, inputs, hidden } = page.index;
  const button = find<HTMLButtonElement>("#play");
  const scrubber = find<HTMLInputElement>("#time");
  const clock = find<HTMLOutputElement>("#clock");
  const speed = find<HTMLSelectElement>("#speed");
  const best = find<HTMLButtonElement>("#best");
  const read = async (file: string) => unpack(await (await get(page.folder + file)).arrayBuffer());
  const loadMotion = remember(async (file) => new Motion(await read(file), world.agents, world.size));
  const loadMind = remember(async (file) => new Mind(await read(file), world.agents, inputs, hidden));

  let time = 0;
  let playing = false;
  let stale = true; // something changed, so draw at the next opportunity
  let colours = readColours();
  let chosen: { side: Side; agent: number } | null = null;
  let mind: Mind | undefined;
  const shown = { left: page.left, right: page.right };

  const slide = (side: Side) =>
    new Slide(find(`.slide[data-side="${side}"]`), world.vision, (agent) => void inspect(side, agent));
  const slides = { left: slide("left"), right: slide("right") };
  const inspector = new Inspector(inputs, world.max_turn);

  async function inspect(side: Side, agent: number) {
    chosen = { side, agent };
    mind = undefined;
    const { relatives, mind: file } = shown[side];
    for (const each of ["left", "right"] as const) {
      slides[each].selected = each === side ? agent : null;
      slides[each].kin = new Set();
    }
    if (page.families) relatives?.forEach((family, other) => {
      if (other !== agent && family === relatives[agent]) slides[side].kin.add(other);
    });
    inspector.open(agent, page.origin(shown[side]));
    stale = true;
    const request = chosen;
    try {
      const loaded = await loadMind(file);
      if (chosen === request) mind = loaded; // ignore it if another creature was chosen meanwhile
      stale = true;
    } catch (error) {
      report(error);
    }
  }

  async function showRight(replay: R) {
    shown.right = replay;
    try {
      const motion = await loadMotion(replay.motion);
      if (shown.right !== replay) return;
      slides.right.show(motion, page.title(replay));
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
    button.textContent = value ? "Pause" : "Play";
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

  scrubber.max = String(world.steps);
  button.addEventListener("click", () => setPlaying(!playing));
  scrubber.addEventListener("input", () => {
    time = Number(scrubber.value);
    stale = true;
  });
  best.addEventListener("click", () => {
    const meals = slides.right.motion!.mealFrames.map((frames) => frames.length);
    void inspect("right", meals.indexOf(Math.max(...meals)));
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    colours = readColours();
    stale = true;
  });
  window.addEventListener("resize", () => (stale = true));

  const [left, right] = await Promise.all([loadMotion(page.left.motion), loadMotion(page.right.motion)]);
  slides.left.show(left, page.title(page.left));
  if (!slides.right.motion) slides.right.show(right, page.title(page.right));
  for (const control of [button, scrubber, best]) control.disabled = false;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) setPlaying(true);
  requestAnimationFrame(tick);
  return showRight;
}
