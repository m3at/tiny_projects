import puppeteer, { type Browser, type Page } from 'puppeteer-core';

/** Chrome without a window, or Firefox with one, as it has no graphics card without. */
export const launch = (firefox = false) =>
  firefox
    ? puppeteer.launch({
        browser: 'firefox',
        executablePath: '/Applications/Firefox.app/Contents/MacOS/firefox',
        headless: false,
      })
    : puppeteer.launch({
        executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        protocolTimeout: 90_000,
        args: [
          '--enable-unsafe-webgpu',
          '--use-angle=metal',
          '--enable-features=WebGPUDeveloperFeatures',
        ],
      });

/** Closes a browser, and ends it if it does not do so by itself. */
export async function close(browser: Browser) {
  const patience = new Promise((resolve) => setTimeout(resolve, 2000, 'late'));
  if ((await Promise.race([browser.close(), patience])) === 'late')
    browser.process()?.kill('SIGKILL');
}

/** Opens the journey and waits until it can take pictures, or fails as soon as the page says that it cannot. */
export async function openJourney(page: Page, url: string) {
  const seen = new Set<string>();
  const broken = new Promise<never>((_, reject) => {
    page.on('console', (m) => {
      const line = `[${m.type()}] ${m.text().slice(0, 1500)}`;
      if (m.type() === 'debug' || seen.has(line)) return;
      seen.add(line);
      console.log(line);
      // By then, shaders that do not compile have been reported.
      if (m.type() === 'error') setTimeout(reject, 300, new Error('the page reported an error'));
    });
    page.once('pageerror', (e) => reject(new Error(`${e}\n${(e as Error).stack}`)));
    page.on('response', (r) => r.status() >= 500 && reject(new Error(`${r.status()} ${r.url()}`)));
  });
  broken.catch(() => {});
  await page.goto(url);
  await Promise.race([page.waitForFunction('window.sim', { timeout: 45_000 }), broken]);
  // Wrapped, as a promise would be waited for.
  return { broken };
}
