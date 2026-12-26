import { test, expect } from "playwright/test";

test("synthetic dashboard and graph explorer", async ({ page }) => {
  page.on("console", message => console.log(`[browser:${message.type()}] ${message.text()}`));
  page.on("requestfailed", request => console.log(`[request-failed] ${request.url()} ${request.failure()?.errorText}`));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "GraphShield-AI" })).toBeVisible();
  await expect(page.getByText("RESEARCH / SIMULATION")).toBeVisible();
  await page.getByLabel("Graph node identifier").fill("acct-001");
  const graphResponse = page.waitForResponse(response => response.url().includes("/v1/graph/acct-001"));
  await page.getByRole("button", { name: "Expand neighborhood" }).click();
  expect((await graphResponse).ok()).toBe(true);
  await expect(page.locator(".graph-result")).toBeVisible();
  await page.screenshot({ path: `test-results/${test.info().project.name}-graph.png`, fullPage: true });
});

test("synthetic review action is present", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Create pending review" })).toBeVisible();
});
