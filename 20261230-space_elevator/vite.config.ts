import { defineConfig } from 'vite';
import { singlePage } from './tools/single-page.ts';

export default defineConfig({
  build: { target: 'firefox162', modulePreload: false, assetsInlineLimit: 1e8 },
  plugins: [singlePage()],
  // Several people edit at once, and a reload would interrupt pictures being taken.
  server: { port: 5190, strictPort: true, hmr: false },
});
