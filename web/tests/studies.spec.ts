import { expect, test } from "@playwright/test";
import { Mind, Motion, type StudyIndex } from "../src/replay";
import { data, expectClose, load, open, python, seek, stat } from "./helpers";

const pages = [
  { name: "competition", chart: "#attack-chart", count: "attacks", left: "scarce", right: "plenty" },
  { name: "groups", chart: "#distance-chart", count: "heavy", left: "valuable_blind", right: "valuable_seeing" },
] as const;

for (const { name, chart, count, left, right } of pages) {
  const folder = `${name}/`;
  const index: StudyIndex = JSON.parse(data(`${folder}index.json`).toString());
  const { agents, size, steps } = index.world;
  const replay = (condition: string) => index.replays.find((r) => r.condition === condition)!;
  const total = (condition: string) => replay(condition)[count === "heavy" ? "heavy_eaten" : "attacks"];

  test.describe(name, () => {
    test("recordings decode to the same as in Python", async () => {
      const shown = replay(name === "groups" ? right : left);
      const motion = new Motion(await load(folder + shown.motion), agents, size);
      const mind = new Mind(await load(folder + shown.mind), agents, index.inputs, index.hidden);
      expect(motion.attacksTotal[steps]).toBe(shown.attacks);
      expect(motion.heavyTotal[steps]).toBe(shown.heavy_eaten);
      const expected = python(`
import json
from pathlib import Path
from evolab.brains import network_policy
from evolab.config import WorldConfig
from evolab.replay import FULL, unpack
d = Path("web/public/data/${name}")
motion, mind = (unpack((d / f).read_bytes()) for f in ("${shown.motion}", "${shown.mind}"))
config = WorldConfig(heavy=5) if "first_heavy" in motion else WorldConfig(attacking=True)
act = network_policy(mind["genomes"][None].astype(float), config, ${index.hidden})
heavy = motion.get("first_heavy", mind["genomes"][:0, :2]).copy()
for step, item, x, y in (motion["heavy_regrown"].T if len(heavy) else []):
    if step <= 250:
        heavy[item] = x, y
print(json.dumps({
  "attacks": motion["attacks"].T[:200].tolist() if "attacks" in motion else [],
  "heavy": (heavy / FULL * ${size}).ravel().tolist(),
  "action": act(mind["senses"][None, :, :, 250] / 255)[0].ravel().tolist(),
}))`);
      for (const [step, attacker, victim] of expected.attacks) {
        expect(motion.victim(attacker, step)).toBe(victim);
      }
      const items = [...Array(motion.heavyItems).keys()];
      expect(items.length).toBe(name === "groups" ? 5 : 0);
      if (items.length) expectClose(items.flatMap((i) => motion.heavyAt(i, 250)), expected.heavy, 1e-6);
      const everyone = [...Array(agents).keys()];
      expectClose(everyone.flatMap((a) => mind.think(a, 250).action), expected.action, 1e-5);
    });

    test("the slides end with the numbers Python counted", async ({ page }) => {
      const problems = await open(page, `/${name}.html`);
      await seek(page, 0);
      await expect(stat(page, "left", count)).toHaveText("0");
      await seek(page, steps);
      for (const [side, condition] of [["left", left], ["right", right]] as const) {
        await expect(stat(page, side, count)).toHaveText(String(total(condition)));
        await expect(stat(page, side, "eaten")).toHaveText(String(replay(condition).eaten));
      }
      expect(problems).toEqual([]);
    });

    test("the chart shows every run and the text is finished", async ({ page }) => {
      await open(page, `/${name}.html`);
      const plotted = index.results[name].conditions;
      const conditions = Object.keys(plotted).filter((key) => !key.endsWith("_strangers"));
      const runs = conditions.reduce((sum, key) => sum + plotted[key].values.length, 0);
      await expect(page.locator(`${chart} .run-dot`)).toHaveCount(runs);
      expect(await page.locator("main").textContent()).not.toMatch(/[A-Z]{4,} [A-Z]{4,}|METHOD/);
    });

    test("a creature can be inspected, also on a phone", async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      const problems = await open(page, `/${name}.html`);
      await page.locator('[data-side="right"] canvas').press("ArrowRight");
      await expect(page.locator("#inspector-title")).toHaveText(/^Creature 1 /);
      await expect(page.locator("#thrust")).not.toBeEmpty();
      if (name === "competition") await expect(page.locator("#attack")).toHaveText(/^(Yes, if near|No)$/);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
      expect(problems).toEqual([]);
    });
  });
}

test("the second slide of the competition page can show another world", async ({ page }) => {
  await open(page, "/competition.html");
  await seek(page, 500);
  const index: StudyIndex = JSON.parse(data("competition/index.json").toString());
  const clones = index.replays.find((r) => r.condition === "scarce_clones")!;
  await page.getByRole("radio", { name: "clones" }).check();
  await expect(page.locator('[data-side="right"] h2')).toHaveText("Little food, clones");
  await expect(stat(page, "right", "attacks")).toHaveText(String(clones.attacks));
});
