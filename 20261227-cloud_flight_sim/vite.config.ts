import { defineConfig } from 'vite';
import { singlePage } from './tools/single-page.ts';

/** Builds one page by itself, because pages that are built together share files. */
const page = (input: string, emptyOutDir: boolean) => ({
  build: { emptyOutDir, rolldownOptions: { input } },
});

export default defineConfig({
  build: { target: 'firefox162', modulePreload: false },
  environments: {
    client: page('index.html', true),
    mobile: { consumer: 'client', ...page('mobile.html', false) },
  },
  builder: {
    async buildApp({ build, environments: { client, mobile } }) {
      if (client) await build(client);
      if (mobile) await build(mobile);
    },
  },
  plugins: [singlePage()],
  server: { port: 5180 },
});
