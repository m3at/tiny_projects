import { globSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname } from 'node:path';
import { parseSync, Visitor } from 'vite';
import { expand } from '../src/shaders/expand.ts';

export const WORD = /[A-Za-z_]\w*/g;
const LETTERS = [...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'];
/** Brief names that mean nothing to WGSL. Single letters are for the variables and words of shaders. */
export const SHORT = LETTERS.flatMap((a) => LETTERS.map((b) => a + b)).filter(
  (name) => !['as', 'do', 'fn', 'if', 'of'].includes(name),
);

/** Whether a text is for people: words in a row, which no code consists of. */
const isProse = (text: string) => text.includes(' ') && !/[^\w\s.,%-]|\.\w/.test(text);

/** The words in everything that a script has in quotes or searches for. */
export function quotedWords(script: string) {
  const quoted: string[] = [];
  new Visitor({
    Literal: ({ value }) => {
      if (value instanceof RegExp) quoted.push(value.source);
      if (typeof value === 'string') quoted.push(value);
    },
    TemplateElement: ({ value }) => quoted.push(value.raw),
  }).visit(parseSync('script.ts', script).program);
  return quoted.join(' ').match(WORD) ?? [];
}

/** The parts of the web that the app has to do with, apart from WebGPU. It needs the words of others for its own things. */
const FAMILIAR =
  /^(?:ARIA|Audio|BaseAudio|Biquad|DOMToken|Document|Dynamics|Element|Event|Focus|Fullscreen|Gain|Gamepad|HTML(?:Canvas|Element|Form|Input|OrSVG)|History|Keyboard|Location|MediaQueryList|Mouse|Navigator|Node|Oscillator|ParentNode|Performance|Pointer|Resize|StereoPanner|UIEvent|URLSearch|User|ViewTransition|Wheel|Window)/;
const MEMBER = /^\s+(?:(?:readonly|get|set) )*([\w$]+)\??[:(<]/;

/** What the properties of the language and of the web are called, by the libraries of TypeScript. */
export function webNames() {
  const { resolve } = createRequire(createRequire(import.meta.url).resolve('typescript'));
  const library = `@typescript/typescript-${process.platform}-${process.arch}/package.json`;
  const files = [
    ...globSync(`${dirname(resolve(library))}/lib/lib.*.d.ts`),
    'node_modules/@webgpu/types/dist/index.d.ts',
  ];
  const names: string[] = [];
  for (const file of files) {
    const familiar = file.includes('lib.dom') ? FAMILIAR : /./;
    let owner = '';
    for (const line of readFileSync(file, 'utf8').split('\n')) {
      const [, , declared] =
        line.match(/^(declare )?(?:interface|type|var|function|class|namespace) (\w+)/) ?? [];
      owner = declared ?? owner;
      const [, name] = line.match(MEMBER) ?? [];
      if (declared) names.push(declared);
      if (name && familiar.test(owner)) names.push(name);
    }
  }
  if (!names.includes('requestAdapter') || !names.includes('getElementById')) {
    throw new Error('the names of the web are missing');
  }
  return names;
}

/**
 * Gives the properties of our own objects short names, except for those in `kept`. Shaders are part of the
 * script as the strings `shaders`, and mention the names in `shared` to refer to the same thing. A script asks for
 * their entry points by strings, or properties, that are nothing but the names in `entries`.
 *
 * A name that anything else in quotes mentions stays, unless that is prose. Keys that a script turns into text, or
 * looks up by a string from elsewhere, have to be in `kept`, or in a Map instead.
 */
export function shortenProperties(
  script: string,
  names: Record<'shaders' | 'shared' | 'entries' | 'kept', Set<string>>,
) {
  const { shaders, shared, entries, kept } = names;
  type Spot = { start: number; end: number };
  const found: (Spot & { name: string; shorthand: boolean })[] = [];
  const code: Spot[] = [];
  const text: string[] = [];
  const property = (key: Spot & { type: string }, computed: boolean, shorthand = false) => {
    if (computed || key.type !== 'Identifier') return;
    found.push({ ...key, name: script.slice(key.start, key.end), shorthand });
  };
  const { program, errors } = parseSync('script.js', script);
  if (errors.length > 0) throw new Error(errors[0]?.message);
  const called = new Set<string>();
  const quote = (value: string, spot: Spot, whole = true) => {
    const asks = whole && entries.has(value);
    if (asks) called.add(value);
    // The bundler joins some shaders.
    if (asks || value.split('\n').every((line) => shaders.has(line))) code.push(spot);
    else if (!isProse(value)) text.push(value);
  };
  new Visitor({
    MemberExpression: (node) => property(node.property, node.computed),
    Property: (node) => property(node.key, node.computed, node.shorthand),
    PropertyDefinition: (node) => property(node.key, node.computed),
    MethodDefinition: (node) => property(node.key, node.computed),
    Literal: (node) => {
      if (node.value instanceof RegExp) text.push(node.value.source);
      if (typeof node.value === 'string') quote(node.value, node);
    },
    TemplateLiteral: ({ quasis }) => {
      for (const node of quasis) {
        quote(node.value.cooked ?? node.value.raw, node, quasis.length === 1);
      }
    },
  }).visit(program);

  const written = new Set(text.join(' ').match(WORD));
  const inShaders = new Set([...shaders].map(expand).join(' ').match(WORD));
  const mentioned = new Set(found.map(({ name }) => name)).union(called);
  const [unused] = entries.difference(mentioned).difference(written);
  if (unused) throw new Error(`nothing asks for the entry point "${unused}" of a shader`);
  const free = SHORT.filter((name) => !mentioned.has(name) && !inShaders.has(name));
  const short = new Map(
    [...mentioned]
      .filter((name) => name.length > 2 && !kept.has(name) && !written.has(name))
      .filter((name) => shared.has(name) || entries.has(name) || !inShaders.has(name))
      .map((name, i) => [name, free[i] ?? name]),
  );
  const edits = [
    ...found.map(({ start, end, name, shorthand }) => {
      const brief = short.get(name) ?? name;
      return { start, end, by: shorthand && brief !== name ? `${brief}:${name}` : brief };
    }),
    ...code.map(({ start, end }) => {
      const by = script.slice(start, end).replace(WORD, (word) => short.get(word) ?? word);
      return { start, end, by };
    }),
  ].sort((a, b) => a.start - b.start);
  let [result, at] = ['', 0];
  for (const { start, end, by } of edits) {
    result += script.slice(at, start) + by;
    at = end;
  }
  return result + script.slice(at);
}
