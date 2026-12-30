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
  await page.goto("/");
  const status = page.locator("#status");
  await expect(status).not.toHaveAttribute("data-state", "running", { timeout: 90_000 });
  await expect(status).toHaveAttribute("data-state", "done");
  const browser: BenchResult = JSON.parse((await status.getAttribute("data-detail"))!);

  const native: BenchResult = JSON.parse(
    execFileSync("uv", ["run", "evolab", "bench", "--json"], { cwd: "..", encoding: "utf8" }),
  );
  expect(browser.eaten).toEqual(native.eaten);
  expectClose(browser.position, native.position);
  expectClose(browser.energy, native.energy);

  console.log(
    `browser ${browser.steps_per_second.toFixed(0)} steps/s, ` +
      `native ${native.steps_per_second.toFixed(0)} steps/s`,
  );
  expect(browser.steps_per_second).toBeGreaterThan(MIN_STEPS_PER_SECOND);
});
