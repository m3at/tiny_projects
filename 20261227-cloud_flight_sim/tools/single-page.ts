import { globSync, readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { brotliCompressSync, gzipSync } from 'node:zlib';
import { type Plugin, parseSync, Visitor } from 'vite';
import { shortenShaders } from './wgsl.ts';

/** Weights of the scattering network. Four digits reproduce its output to well below 1%. */
const roundWeights = (json: string) =>
  JSON.stringify(JSON.parse(json), (_, value) =>
    typeof value === 'number' ? Number(value.toPrecision(4)) : value,
  );

/** What the scripts have in quotes or search for, such as entry points of shaders and code to replace in them. */
function quotedWords() {
  const quoted: string[] = [];
  for (const file of globSync('src/**/*.ts', { exclude: ['**/*.test.ts'] })) {
    new Visitor({
      Literal: ({ value }) => {
        if (value instanceof RegExp) quoted.push(value.source);
        if (typeof value === 'string') quoted.push(value);
      },
      TemplateElement: ({ value }) => quoted.push(value.raw),
    }).visit(parseSync(file, readFileSync(file, 'utf8')).program);
  }
  return quoted.join(' ').match(/[A-Za-z_]\w*/g) ?? [];
}

const readShaders = () =>
  Object.fromEntries(
    globSync('src/shaders/*.wgsl').map((file) => [basename(file), readFileSync(file, 'utf8')]),
  );

/** Bytes that the page may take up when a server compresses it with Brotli. */
const LIMIT = 128_000;

/** Builds the app into one HTML file without any other request. */
export function singlePage(): Plugin {
  let shaders: Record<string, string> | undefined;
  return {
    name: 'single-page',
    apply: 'build',
    enforce: 'pre',
    load(id) {
      const [path = ''] = id.split('?');
      if (path.endsWith('.wgsl')) {
        shaders ??= shortenShaders(readShaders(), quotedWords());
        return `export default ${JSON.stringify(shaders[basename(path)])}`;
      }
      if (path.endsWith('weights.json')) return roundWeights(readFileSync(path, 'utf8'));
      return undefined;
    },
    generateBundle: {
      order: 'post',
      handler(_, bundle) {
        const page = bundle['index.html'];
        if (page?.type !== 'asset') throw new Error('no index.html in the build');
        let html = String(page.source).replace(/>\s+</g, '><');
        for (const [name, file] of Object.entries(bundle)) {
          if (file === page) continue;
          // As functions, because `$` means something in replacement strings.
          if (file.type === 'chunk') {
            const script = file.code.trim().replaceAll('</script', '<\\/script');
            html = html
              .replace(new RegExp(`<script[^>]*${name}[^>]*></script>`), '')
              .replace('</body>', () => `<script type="module">${script}</script></body>`);
          } else {
            const link = new RegExp(`<link[^>]*${name}[^>]*>`);
            if (!link.test(html)) throw new Error(`${name} cannot be part of the page`);
            html = html.replace(link, () => `<style>${String(file.source).trim()}</style>`);
          }
          delete bundle[name];
        }
        page.source = html;
        const sizes = { raw: html, gzip: gzipSync(html), Brotli: brotliCompressSync(html) };
        const report = Object.entries(sizes).map(
          ([name, data]) => `${name} ${(Buffer.byteLength(data) / 1000).toFixed(1)} kB`,
        );
        this.info(report.join(', '));
        if (sizes.Brotli.length > LIMIT) this.error('the page has grown too large');
      },
    },
  };
}
