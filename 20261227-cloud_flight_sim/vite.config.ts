import { defineConfig } from 'vite';
import { singlePage } from './tools/single-page.ts';

export default defineConfig({
  build: { target: 'firefox162', modulePreload: false },
  plugins: [singlePage()],
  server: { port: 5180 },
});
