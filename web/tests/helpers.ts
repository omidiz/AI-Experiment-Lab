import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { expect, type Page } from "@playwright/test";
import { unpack } from "../src/replay";

export const data = (file: string) => readFileSync(`public/data/${file}`);
export const load = (file: string) => {
  const bytes = data(file);
  return unpack(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) as ArrayBuffer);
};

export const python = (code: string) =>
  JSON.parse(execFileSync("uv", ["run", "python", "-c", code], { cwd: "..", encoding: "utf8" }));

export function expectClose(actual: number[], expected: number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  const worst = Math.max(...actual.map((value, i) => Math.abs(value - expected[i])));
  expect(worst).toBeLessThan(tolerance);
}

/** Opens the page paused at the start, and fails the test on any error or outside request. */
export async function open(page: Page, address = "/") {
  const problems: string[] = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("request", (request) => {
    if (!/^(http:\/\/localhost:|data:|blob:)/.test(request.url())) problems.push(request.url());
  });
  await page.goto(address);
  await expect(page.locator("#play")).toBeEnabled();
  if ((await page.locator("#play").textContent()) === "Pause") await page.locator("#play").click();
  return problems;
}

export const stat = (page: Page, side: string, name: string) =>
  page.locator(`[data-side="${side}"] [data-stat="${name}"]`);
export const seek = (page: Page, step: number) => page.locator("#time").fill(String(step));
