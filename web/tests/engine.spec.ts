import { execFileSync } from "node:child_process";
import { expect, test } from "@playwright/test";
import type { BenchResult } from "../src/protocol";

const MIN_STEPS_PER_SECOND = 30; // below this a live world would not look smooth

function expectClose(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  const worst = Math.max(...actual.map((value, i) => Math.abs(value - expected[i])));
  expect(worst).toBeLessThan(1e-6);
}

test("the engine in the browser matches native Python and is fast enough", async ({ page }) => {
  await page.goto("/check.html");
  const status = page.locator("#status");
  await expect(status).not.toHaveAttribute("data-state", "running", { timeout: 90_000 });
  await expect(status).toHaveAttribute("data-state", "done");
  const results: BenchResult[] = JSON.parse((await status.getAttribute("data-detail"))!);
  expect(results.map((r) => r.policy)).toEqual(["network", "greedy", "social"]);

  for (const browser of results) {
    const native: BenchResult = JSON.parse(
      execFileSync("uv", ["run", "evolab", "bench", "--json", "--policy", browser.policy], {
        cwd: "..",
        encoding: "utf8",
      }),
    );
    expect(browser.eaten).toEqual(native.eaten);
    expect(browser.gifts).toEqual(native.gifts);
    expect(browser.attacks).toEqual(native.attacks);
    expect(browser.heavy_eaten).toEqual(native.heavy_eaten);
    if (browser.policy === "social") {
      expect(Math.max(...native.gifts)).toBeGreaterThan(0); // the new rules did take part
      expect(Math.max(...native.attacks)).toBeGreaterThan(0);
      expect(native.heavy_eaten[0]).toBeGreaterThan(0);
    }
    expectClose(browser.position, native.position);
    expectClose(browser.energy, native.energy);

    console.log(
      `${browser.policy}: browser ${browser.steps_per_second.toFixed(0)} steps/s, ` +
        `native ${native.steps_per_second.toFixed(0)} steps/s`,
    );
    expect(browser.steps_per_second).toBeGreaterThan(MIN_STEPS_PER_SECOND);
  }
});
