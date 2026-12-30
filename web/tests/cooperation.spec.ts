import { expect, test } from "@playwright/test";
import { type StudyIndex, Mind, Motion } from "../src/replay";
import { data, expectClose, load, open, python, seek, stat } from "./helpers";

const folder = "cooperation/";
const index: StudyIndex = JSON.parse(data(`${folder}index.json`).toString());
const { agents, size, steps } = index.world;
const strangers = index.replays.find((r) => r.family === 1)!;
const largest = index.replays[index.replays.length - 1];

test("gifts and decisions decode to the same as in Python", async () => {
  const motion = new Motion(await load(folder + largest.motion), agents, size);
  const mind = new Mind(await load(folder + largest.mind), agents, index.inputs, index.hidden);
  expect(motion.giftsTotal[steps]).toBe(largest.gifts);
  const expected = python(`
import json
from pathlib import Path
from evolab.brains import network_policy
from evolab.config import WorldConfig
from evolab.replay import unpack
d = Path("web/public/data/cooperation")
motion, mind = (unpack((d / f).read_bytes()) for f in ("${largest.motion}", "${largest.mind}"))
act = network_policy(mind["genomes"][None].astype(float), WorldConfig(giving=True), ${index.hidden})
print(json.dumps({
  "gifts": motion["gifts"].T[:200].tolist(),
  "action": act(mind["senses"][None, :, :, 250] / 255)[0].ravel().tolist(),
}))`);
  for (const [step, giver, receiver] of expected.gifts) expect(motion.receiver(giver, step)).toBe(receiver);
  const everyone = [...Array(agents).keys()];
  expectClose(everyone.flatMap((a) => mind.think(a, 250).action), expected.action, 1e-5);
});

test("the slides end with the numbers Python counted, for every family size", async ({ page }) => {
  const problems = await open(page, "/cooperation.html");
  await seek(page, 0);
  await expect(stat(page, "right", "gifts")).toHaveText("0");
  await seek(page, steps);
  await expect(stat(page, "left", "gifts")).toHaveText(String(strangers.gifts));
  await expect(stat(page, "left", "eaten")).toHaveText(String(strangers.eaten));
  for (const replay of [...index.replays].reverse()) {
    await page.getByRole("radio", { name: String(replay.family), exact: true }).check();
    const title = replay.family === 1 ? "Strangers" : `Families of ${replay.family}`;
    await expect(page.locator('[data-side="right"] h2')).toHaveText(title);
    await expect(stat(page, "right", "gifts")).toHaveText(String(replay.gifts));
  }
  expect(problems).toEqual([]);
});

test("the charts show every run", async ({ page }) => {
  await open(page, "/cooperation.html");
  const count = (result: StudyIndex["results"][string], names: string[]) =>
    names.reduce((sum, name) => sum + result.conditions[name].values.length, 0);
  const families = index.replays.map((r) => r.condition);
  await expect(page.locator("#giving-chart .run-dot")).toHaveCount(count(index.results.giving, families));
  await expect(page.locator("#heavy-chart .run-dot")).toHaveCount(
    count(index.results.heavy, Object.keys(index.results.heavy.conditions)),
  );
});

test("a creature can be inspected, including its decision to give", async ({ page }) => {
  const problems = await open(page, "/cooperation.html");
  await page.locator('[data-side="right"] canvas').press("ArrowRight");
  await expect(page.locator("#inspector-title")).toHaveText("Creature 1 in families of 8");
  await expect(page.locator("#give")).toHaveText(/^(Yes, if near|No)$/);
  expect(problems).toEqual([]);
});

test("nothing overflows on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, "/cooperation.html");
  await page.locator("#best").click();
  await expect(page.locator("#thrust")).not.toBeEmpty();
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
});
