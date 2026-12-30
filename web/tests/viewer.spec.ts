import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";
import { type Index, Mind, Motion, unpack } from "../src/replay";

const data = (file: string) => readFileSync(`public/data/${file}`);
const index: Index = JSON.parse(data("index.json").toString());
const last = index.replays[index.replays.length - 1];
const load = (file: string) => {
  const bytes = data(file);
  return unpack(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) as ArrayBuffer);
};

const python = (code: string) =>
  JSON.parse(execFileSync("uv", ["run", "python", "-c", code], { cwd: "..", encoding: "utf8" }));

function expectClose(actual: number[], expected: number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  const worst = Math.max(...actual.map((value, i) => Math.abs(value - expected[i])));
  expect(worst).toBeLessThan(tolerance);
}

/** Opens the page paused at the start, and fails the test on any error or outside request. */
async function open(page: Page) {
  const problems: string[] = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("request", (request) => {
    if (!/^(http:\/\/localhost:|data:|blob:)/.test(request.url())) problems.push(request.url());
  });
  await page.goto("/");
  await expect(page.locator("#play")).toBeEnabled();
  if ((await page.locator("#play").textContent()) === "Pause") await page.locator("#play").click();
  return problems;
}

const stat = (page: Page, side: string, name: string) =>
  page.locator(`[data-side="${side}"] [data-stat="${name}"]`);
const seek = (page: Page, step: number) => page.locator("#time").fill(String(step));

test("recordings decode to the same world as in Python", async () => {
  const { agents, food, size, steps } = index.world;
  const motion = new Motion(await load(last.motion), agents, food, size);
  const mind = new Mind(await load(last.mind), agents, index.inputs, index.hidden);
  const expected = python(`
import json, numpy as np
from pathlib import Path
from evolab.brains import network_policy
from evolab.replay import FULL, unpack
d = Path("web/public/data")
motion, mind = (unpack((d / f).read_bytes()) for f in ("${last.motion}", "${last.mind}"))
act = network_policy(mind["genomes"][None].astype(float), ${index.hidden})
frames = [0, 1, 500, ${steps}]
print(json.dumps({
  "frames": frames,
  "x": [(motion["position"][:, 0, f] / FULL * ${size}).tolist() for f in frames],
  "angle": [(motion["heading"][:, f] / FULL * 2 * np.pi).tolist() for f in frames],
  "energy": [(motion["energy"][:, f] / 100).tolist() for f in frames],
  "action": [act(mind["senses"][None, :, :, f] / 255)[0].ravel().tolist() for f in frames],
}))`);
  const everyone = [...Array(agents).keys()];
  expected.frames.forEach((frame: number, i: number) => {
    expectClose(everyone.map((a) => motion.x(a, frame)), expected.x[i], 1e-9);
    expectClose(everyone.map((a) => motion.angle(a, frame)), expected.angle[i], 1e-9);
    expectClose(everyone.map((a) => motion.energy(a, frame)), expected.energy[i], 1e-9);
    expectClose(everyone.flatMap((a) => mind.think(a, frame).action), expected.action[i], 1e-5);
  });
});

test("both worlds start alike and end with the numbers Python counted", async ({ page }) => {
  const problems = await open(page);
  await seek(page, 0);
  for (const side of ["left", "right"]) await expect(stat(page, side, "eaten")).toHaveText("0");
  await seek(page, index.world.steps);
  for (const [side, replay] of [["left", index.replays[0]], ["right", last]] as const) {
    await expect(stat(page, side, "eaten")).toHaveText(String(replay.eaten));
    await expect(stat(page, side, "alive")).toHaveText(String(replay.alive));
  }
  expect(problems).toEqual([]);
});

test("playback runs, pauses, and restarts from the end", async ({ page }) => {
  await open(page);
  const time = async () => Number(await page.locator("#time").inputValue());
  await seek(page, 100);
  await page.locator("#play").click();
  await expect.poll(time).toBeGreaterThan(105);
  await page.locator("#play").click();
  const paused = await time();
  await page.waitForTimeout(300);
  expect(await time()).toBe(paused);
  await seek(page, index.world.steps);
  await page.locator("#play").click();
  await expect.poll(time).toBeLessThan(100);
});

test("another generation can be put on the right slide", async ({ page }) => {
  const problems = await open(page);
  await seek(page, index.world.steps);
  for (const generation of [1, 10]) {
    await page.getByRole("radio", { name: String(generation), exact: true }).check();
    await expect(page.locator('[data-side="right"] h2')).toHaveText(`Generation ${generation}`);
    const { eaten } = index.replays.find((r) => r.generation === generation)!;
    await expect(stat(page, "right", "eaten")).toHaveText(String(eaten));
  }
  await expect(stat(page, "left", "eaten")).toHaveText(String(index.replays[0].eaten));
  expect(problems).toEqual([]);
});

test("a creature can be inspected by pointer and by keyboard", async ({ page }) => {
  const problems = await open(page);
  await seek(page, 500);
  const { agents, food, size } = index.world;
  const motion = new Motion(await load(last.motion), agents, food, size);
  const mind = new Mind(await load(last.mind), agents, index.inputs, index.hidden);
  const canvas = page.locator('[data-side="right"] canvas');
  const box = (await canvas.boundingBox())!;
  const agent = 4;
  await canvas.click({
    position: { x: (motion.x(agent, 500) / size) * box.width, y: (motion.y(agent, 500) / size) * box.height },
  });
  await expect(page.locator("#inspector-title")).toHaveText(`Creature ${agent + 1} of generation 200`);
  const speed = `${Math.round(mind.think(agent, 500).action[0] * 100)}%`;
  await expect(page.locator("#thrust")).toHaveText(speed);
  await expect(page.locator("#inspector-state")).toContainText(`eaten ${motion.eaten(agent, 500)} `);

  await canvas.press("ArrowRight");
  await expect(page.locator("#inspector-title")).toHaveText(`Creature ${agent + 2} of generation 200`);
  await page.locator('[data-side="left"] canvas').press("ArrowRight");
  await expect(page.locator("#inspector-title")).toHaveText("Creature 1 of generation 0");
  expect(problems).toEqual([]);
});

test("a missing recording is reported", async ({ page }) => {
  await page.route("**/motion-0010.bin", (route) => route.abort());
  await page.goto("/");
  await page.getByRole("radio", { name: "10", exact: true }).check();
  await expect(page.getByRole("alert")).toContainText("could not be loaded");
});

test.describe("on a phone, with reduced motion", () => {
  test.use({ viewport: { width: 390, height: 844 }, contextOptions: { reducedMotion: "reduce" } });

  test("nothing overflows and nothing moves by itself", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator("#play")).toBeEnabled();
    await expect(page.locator("#play")).toHaveText("Play");
    await page.locator("#best").click();
    await expect(page.locator("#thrust")).not.toBeEmpty();
    const excess = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(excess).toBeLessThanOrEqual(0);
  });
});
