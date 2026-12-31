import type { Plugin } from 'vite';

/** Drops comments and indentation of shaders. */
const strip = (code: string) =>
  code
    .replace(/\/\/.*$/gm, '')
    .replace(/^\s+/gm, '')
    .replace(/[ \t]+$/gm, '')
    .replace(/ *([{};,=+*<>()]) */g, '$1');

/** Puts scripts and styles into the page, so that the journey is one file. */
export const singlePage = (): Plugin => ({
  name: 'single-page',
  apply: 'build',
  enforce: 'pre',
  transform(code, id) {
    if (!id.endsWith('.wgsl?raw')) return;
    const text = JSON.parse(code.replace(/^export default /, '').replace(/;?\s*$/, '')) as string;
    return { code: `export default ${JSON.stringify(strip(text))}`, map: null };
  },
  generateBundle: {
    order: 'post',
    handler(_, bundle) {
      const page = bundle['index.html'];
      if (page?.type !== 'asset') throw new Error('no page');
      let html = String(page.source);
      for (const [name, file] of Object.entries(bundle)) {
        if (file === page) continue;
        const own = name.replaceAll('.', '\\.');
        if (file.type === 'chunk') {
          const script = file.code.replaceAll('</script', '<\\/script');
          html = html.replace(new RegExp(`\\s*<script[^>]*${own}[^>]*></script>`), '');
          html = html.replace('</body>', () => `<script type="module">${script}</script></body>`);
        } else if (name.endsWith('.css')) {
          html = html.replace(
            new RegExp(`<link[^>]*${own}[^>]*>`),
            () => `<style>${file.source}</style>`,
          );
        } else {
          this.warn(`${name} stays a file of its own`);
          continue;
        }
        delete bundle[name];
      }
      page.source = html;
    },
  },
});
