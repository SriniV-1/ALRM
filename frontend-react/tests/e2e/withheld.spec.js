import { test, expect } from "@playwright/test";

test("benchmark displays only the safe refusal and stops before redlining", async ({ page }) => {
  const message = "The model response was withheld for safety.";
  let edits = 0;
  await page.route("**/health", route => route.fulfill({ json: { version: "stub" } }));
  await page.route("**/limits", route => route.fulfill({ status: 503 }));
  await page.route("**/warmup", route => route.fulfill({ json: { status: "ok" } }));
  await page.route("**/redline", route => { edits++; return route.abort(); });
  await page.route("**/benchmark", route => route.fulfill({
    status: 502, json: { code: "output_withheld", detail: message, ignored: "PRIVATE_MARKER" },
  }));
  await page.goto("/app");
  await page.locator(".clause-textarea").fill("Each party is liable for up to ten dollars in direct losses.");
  await page.getByRole("button", { name: "Benchmark", exact: true }).click();
  await expect(page.getByText(message, { exact: false })).toBeVisible();
  await expect(page.locator("body")).not.toContainText("PRIVATE_MARKER");
  expect(edits).toEqual(0);
});
