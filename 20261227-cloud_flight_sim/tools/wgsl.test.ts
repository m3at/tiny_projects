import { globSync, readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { runnerImport } from 'vite';
import { expect, test } from 'vitest';
import { shake } from '../src/gpu/reflect.ts';
import * as plain from '../src/shaders/index.ts';
import { singlePage } from './single-page.ts';
import { shortenShaders } from './wgsl.ts';

const TOKEN = /[A-Za-z_]\w*|\d*\.?\d[\w.]*|->|&&|\|\||<<|>>|\+\+|--|[-+*/%&|^=!<>]=|\S/g;
const tokens = (code: string) => code.replace(/\/\/.*$/gm, '').match(TOKEN) ?? [];
const isName = (token = '') => /^[A-Za-z_]/.test(token);

test('shortened shaders differ in nothing but names', () => {
  const shaders = Object.fromEntries(
    globSync('src/shaders/*.wgsl').map((file) => [basename(file), readFileSync(file, 'utf8')]),
  );
  const short = shortenShaders(shaders, []);
  for (const [file, code] of Object.entries(shaders)) {
    const [before, after] = [tokens(code), tokens(short[file] ?? '')];
    const shape = (list: string[]) =>
      list.map((t) => (isName(t) ? 'name' : /\d/.test(t) ? Number.parseFloat(t) : t));
    expect(shape(after), file).toEqual(shape(before));
  }
});

test('names stay apart, and those that something else refers to stay as they are', () => {
  const shaders = {
    'a.wgsl': `
      struct Inner { width: f32 }
      struct Uniforms { inner: Inner, strength: f32 }
      struct Private { width: f32, thickness: f32 }
      @group(0) @binding(0) var<uniform> uniforms: Uniforms;
      fn helper(first: f32, second: f32) -> f32 { return first - second; }`,
    'b.wgsl': `
      @compute @workgroup_size(8, 8)
      fn main(@builtin(global_invocation_id) id: vec3u) {
        let distance = helper(uniforms.strength, uniforms.inner.width);
        var private_ = Private(distance, 0.50);
        if (length(vec2f(distance)) > 1.0) { private_.thickness = f32(id.x); }
      }`,
  };
  expect(shortenShaders(shaders, ['main'])).toEqual({
    'a.wgsl':
      'struct d{width:f32}struct e{inner:d,strength:f32}struct f{width:f32,h:f32}' +
      '@group(0)@binding(0)var<uniform>uniforms:e;fn g(a:f32,b:f32)->f32{return a - b;}',
    'b.wgsl':
      '@compute @workgroup_size(8,8)fn main(@builtin(global_invocation_id)a:vec3u)' +
      '{let b=g(uniforms.strength,uniforms.inner.width);var c=f(b,.50);' +
      'if(length(vec2f(b))>1.){c.h=f32(a.x);}}',
  });
});

/** Every complete module, some of which take the code of the network. */
const modules = (shaders: object) =>
  Object.entries(shaders)
    .filter(([name]) => name.endsWith('Shader'))
    .map(([name, shader]): [string, string] => [
      name,
      typeof shader === 'function' ? shader('') : shader,
    ]);

test('the shaders of the build have the entry points and bindings that the app asks for', async () => {
  const { module } = await runnerImport<typeof plain>('./src/shaders/index.ts', {
    configFile: false,
    logLevel: 'silent',
    plugins: [{ ...singlePage(), apply: 'serve' }],
  });
  const built = Object.fromEntries(modules(module));
  for (const [name, code] of modules(plain)) {
    const short = built[name] ?? '';
    expect(short.length, name).toBeLessThan(0.8 * code.length);
    for (const [, entry = ''] of code.matchAll(/@(?:compute|vertex|fragment)\b[^{]*?\bfn (\w+)/g)) {
      const bound = (source: string) =>
        shake(source, entry).bindings.map((b) => [b.name, b.binding]);
      expect(short, name).toMatch(new RegExp(`\\bfn ${entry}\\(`));
      expect(bound(short), `${name}, ${entry}`).toEqual(bound(code));
    }
  }
  // Without what is rare, there is less to it.
  const everything = (code = '') => code.match(/EVERYTHING ?= ?(\w+)/)?.[1];
  expect(everything(built.surfaceShader)).toBe('true');
  expect(everything(built.plainSurfaceShader)).toBe('false');
});
