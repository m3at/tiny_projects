import { globSync, readFileSync } from 'node:fs';
import { basename, resolve } from 'node:path';
import { brotliCompressSync, gzipSync } from 'node:zlib';
import { minify } from 'terser';
import { type Plugin, runnerImport } from 'vite';
import { quotedWords, shortenProperties, WORD, webNames } from './names.ts';
import { abridge, foldShaders, shortenShaders } from './wgsl.ts';

/** What the scripts have in quotes or search for, such as entry points of shaders and code to replace in them. */
const quotedInScripts = () =>
  globSync('src/**/*.ts', { exclude: ['**/*.test.ts'] }).flatMap((file) =>
    quotedWords(readFileSync(file, 'utf8')),
  );

/** All shaders by their file names, among them the constants that scripts give them. */
async function readShaders() {
  const { module } = await runnerImport<{ constants: string }>('./src/shaders/constants.ts', {
    configFile: false,
    logLevel: 'silent',
  });
  const files = globSync('src/shaders/*.wgsl');
  return Object.fromEntries([
    ['constants.ts', module.constants],
    ...files.map((file) => [basename(file), readFileSync(file, 'utf8')]),
  ]);
}

/** Bytes that each page may take up when a server compresses it with Brotli. */
const LIMIT = 128_000;

async function shorten() {
  // None of them refers to a single letter.
  const kept = quotedInScripts().filter((name) => name.length > 1);
  const { shaders, ...names } = shortenShaders(foldShaders(await readShaders(), kept), kept);
  const abridged = Object.entries(shaders).map(([file, code]) => [file, abridge(code)]);
  return { shaders: Object.fromEntries(abridged) as typeof shaders, ...names };
}

/** Shortens a script further than the bundler does. `page` and its settings refer to some names in it. */
async function shrink(script: string, page: string, shaders: ReturnType<typeof shortenShaders>) {
  const settings = readFileSync('src/app/settings.ts', 'utf8');
  const kept = new Set([...webNames(), ...(page.concat(settings).match(WORD) ?? [])]);
  const named = shortenProperties(script, {
    shaders: new Set(Object.values(shaders.shaders)),
    shared: shaders.shared,
    entries: shaders.entries,
    kept,
  });
  // The names that the bundler gives to variables compress better than those of terser.
  const { code = '' } = await minify(named, {
    module: true,
    mangle: false,
    compress: { passes: 2, pure_getters: true, unsafe: true },
  });
  return code;
}

/** Builds each page into one HTML file without any other request. */
export function singlePage(): Plugin {
  let shaders: ReturnType<typeof shorten> | undefined;
  return {
    name: 'single-page',
    apply: 'build',
    enforce: 'pre',
    async load(id) {
      const [path = ''] = id.split('?');
      if (/\/src\/shaders\/(?:constants\.ts|\w+\.wgsl)$/.test(path)) {
        shaders ??= shorten();
        const code = JSON.stringify((await shaders).shaders[basename(path)]);
        const start = path.endsWith('.ts') ? 'export const constants =' : 'export default';
        return `import { expand } from '${resolve('src/shaders/expand.ts')}'; ${start} expand(${code})`;
      }
      return undefined;
    },
    generateBundle: {
      order: 'post',
      async handler(_, bundle) {
        const page = Object.values(bundle).find(({ fileName }) => fileName.endsWith('.html'));
        if (page?.type !== 'asset' || !shaders)
          throw new Error('no page with shaders in the build');
        let html = String(page.source).replace(/>\s+</g, '><');
        for (const [name, file] of Object.entries(bundle)) {
          if (file === page) continue;
          // As functions, because `$` means something in replacement strings.
          if (file.type === 'chunk') {
            const code = await shrink(file.code, html, await shaders);
            const script = code.replaceAll('</script', '<\\/script');
            html = html
              .replace(new RegExp(`<script[^>]*${name}[^>]*></script>`), '')
              .replace('</body>', () => `<script type="module">${script}</script></body>`);
          } else {
            const style = String(file.source);
            const { entries } = await shaders;
            const torn = [...entries].find((entry) => new RegExp(`[.#]${entry}\\b`).test(style));
            if (torn) throw new Error(`the entry point "${torn}" would rename a class or an id`);
            const link = new RegExp(`<link[^>]*${name}[^>]*>`);
            if (!link.test(html)) throw new Error(`${name} cannot be part of the page`);
            html = html.replace(link, () => `<style>${style.trim()}</style>`);
          }
          delete bundle[name];
        }
        page.source = html;
        const sizes = { raw: html, gzip: gzipSync(html), Brotli: brotliCompressSync(html) };
        const report = Object.entries(sizes).map(
          ([name, data]) => `${name} ${(Buffer.byteLength(data) / 1000).toFixed(1)} kB`,
        );
        this.info(`${page.fileName}: ${report.join(', ')}`);
        if (sizes.Brotli.length > LIMIT) this.error(`${page.fileName} has grown too large`);
      },
    },
  };
}
