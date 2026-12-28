import { globSync, readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { runnerImport } from 'vite';
import { expect, test } from 'vitest';
import { create, globals } from 'webgpu';
import { PANELS } from '../src/cockpit/panels.ts';
import { shake } from '../src/gpu/reflect.ts';
import { networkWgsl } from '../src/model/network.ts';
import * as plain from '../src/shaders/index.ts';
import { singlePage } from './single-page.ts';
import { foldShaders, shortenShaders } from './wgsl.ts';

const TOKEN = /[A-Za-z_]\w*|\d*\.?\d[\w.]*|->|&&|\|\||<<|>>|\+\+|--|[-+*/%&|^=!<>]=|\S/g;
const tokens = (code: string) => code.replace(/\/\/.*$/gm, '').match(TOKEN) ?? [];
const isName = (token = '') => /^[A-Za-z_]/.test(token);

test('shortened shaders differ in nothing but names', () => {
  const shaders = Object.fromEntries(
    globSync('src/shaders/*.wgsl').map((file) => [basename(file), readFileSync(file, 'utf8')]),
  );
  const { shaders: short } = shortenShaders(shaders, []);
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
      var<uniform> uniforms: Uniforms;
      fn helper(first: f32, second: f32) -> f32 { return first - second; }`,
    'b.wgsl': `
      @compute @workgroup_size(8, 8)
      fn main(@builtin(global_invocation_id) id: vec3u) {
        let distance = helper(uniforms.strength, uniforms.inner.width);
        var private_ = Private(distance, 0.50);
        if (length(vec2f(distance)) > 1.0) { private_.thickness = f32(id.x); }
      }`,
  };
  const { shaders: short, shared } = shortenShaders(shaders, ['main']);
  expect(shared).toEqual(new Set(['uniforms', 'inner', 'strength', 'width']));
  expect(short).toEqual({
    'a.wgsl':
      'struct d{width:f32}struct e{inner:d,strength:f32}struct f{width:f32,h:f32}' +
      'var<uniform>uniforms:e;fn g(a:f32,b:f32)->f32{return a-b;}',
    'b.wgsl':
      '@compute @workgroup_size(8,8)fn main(@builtin(global_invocation_id)a:vec3u)' +
      '{let b=g(uniforms.strength,uniforms.inner.width);var c=f(b,.50);' +
      'if(length(vec2f(b))>1.){c.h=f32(a.x);}}',
  });
});

test('variables may share their name with a function, but not with what they are used along with', () => {
  const code =
    'var tile: vec2f; fn edge(x: f32) -> f32 { return x; } fn f(edge: f32) -> f32 { let tile = edge; return tile; }' +
    'fn g(x: f32) -> f32 { let edge = edge(x); return edge; }';
  expect(shortenShaders({ 'a.wgsl': code }, []).shaders['a.wgsl']).toBe(
    'var tile:vec2f;fn b(a:f32)->f32{return a;}fn f(a:f32)->f32{let tile=a;return tile;}' +
      'fn g(a:f32)->f32{let b=b(a);return b;}',
  );
});

test('values move to where they are used, unless that could change them', () => {
  const folded = (body: string) => {
    const code = foldShaders({ 'a.wgsl': `fn f(p: vec3f) -> f32 { ${body} }` }, [])['a.wgsl'];
    return code?.slice(code.indexOf('{') + 1, -1);
  };
  expect(folded('let a = p.x + 1.0; let b = a * 2.0; return b;')).toBe('return (p.x+1.)*2.;');
  expect(folded('let a = -p.x; return max(1.0 - a, a.x);')).toBe(
    'let a=-p.x;return max(1.-a,a.x);',
  );
  expect(folded('let a = p.x < p.y; return g(a);')).toBe('return g((p.x<p.y));');
  expect(folded('let a = p.x; let c = q; return c.a + a;')).toBe('return q.a+p.x;');
  // Values that change in between, and loops that would repeat the work or blocks that may skip it.
  for (const kept of [
    'let a=v;v+=1.;return a;',
    'let a=v;let b=g(&v);return b+a*b;',
    'let a=v;return g(&v)+a;',
    'let a=g(&v);return v+a;',
    'let a=g(p);for(var i=0;i<a;i++){v+=1.;}return v;',
    'let a=g(p);if(v>0.){v=a;}return v;',
    'let a:f32=1;return a;',
  ]) {
    expect(folded(kept)).toBe(kept);
  }
});

test('constants give way to their values, unless scripts refer to them', () => {
  const shaders = {
    'a.wgsl':
      'const A = 2.0; const B = A + 1.0; const C = vec2f(A, B); const D = 1; const E = 5; const F = 3;',
    'b.wgsl':
      'const D = 2; fn f() -> f32 { const F = 4; return A * B + C.x + C.y + f32(D + E + F); }',
  };
  expect(foldShaders(shaders, ['E'])).toEqual({
    'a.wgsl': 'const B=2.+1.;\nconst C=vec2f(2.,B);\nconst D=1;\nconst E=5;\nconst F=3;',
    'b.wgsl': 'const D=2;\nfn f()->f32{const F=4;return 2.*B+C.x+C.y+f32(D+E+F);}',
  });
});

test('whole numbers lose their point only where they still count as fractions', () => {
  const short = (expression: string) =>
    shortenShaders({ 'a.wgsl': `fn f(p: f32) -> f32 { return ${expression}; }` }, ['f', 'g'])
      .shaders['a.wgsl']?.match(/return(.*);/)?.[1]
      ?.trim();
  expect(short('g(2.0, p + 1.0) * (1.0 - p)')).toBe('g(2,a+1)*(1-a)');
  expect(short('(8 - 1.0) / 2.0')).toBe('(8-1.)/2.');
  expect(short('max(1.0, 3.0) / 2.0')).toBe('max(1,3)/2.');
  expect(short('p * 2.0 / 3.0')).toBe('a*2./3.');
  expect(short('bitcast<f32>(bitcast<u32>(1.0))')).toBe('bitcast<f32>(bitcast<u32>(1.))');
});

/** Every complete module, some of which take the code of the network, or the name of a panel. */
const modules = (shaders: object) =>
  Object.entries(shaders)
    .filter(([name]) => name.endsWith('Shader'))
    .flatMap(([name, shader]): [string, string][] => {
      if (typeof shader !== 'function') return [[name, shader]];
      const variants = name === 'panelShader' ? Object.keys(PANELS) : [networkWgsl(null)];
      return variants.map((variant, i) => [`${name} ${i}`, shader(variant)]);
    });

// Has to outlive whatever it creates.
const gpu = create([]);

/** What Chrome would say against a shader, on machines that can tell. */
async function compiler() {
  Object.assign(globalThis, globals);
  const adapter = await gpu.requestAdapter();
  const device = await adapter?.requestDevice({
    requiredFeatures: ['float32-filterable', 'rg11b10ufloat-renderable'].filter((feature) =>
      adapter.features.has(feature),
    ) as GPUFeatureName[],
  });
  return async (code: string) => {
    device?.pushErrorScope('validation');
    const info = await device?.createShaderModule({ code }).getCompilationInfo();
    await device?.popErrorScope();
    return (
      info?.messages.filter(({ type }) => type === 'error').map(({ message }) => message) ?? []
    );
  };
}

test('the shaders of the build compile, with the entry points and bindings that the app asks for', async () => {
  const { module } = await runnerImport<typeof plain>('./src/shaders/index.ts', {
    configFile: false,
    logLevel: 'silent',
    plugins: [{ ...singlePage(), apply: 'serve' }],
  });
  const built = Object.fromEntries(modules(module));
  const errors = await compiler();
  for (const [name, code] of modules(plain)) {
    const short = built[name] ?? '';
    expect(short.length, name).toBeLessThan(0.8 * code.length);
    for (const [, entry = ''] of code.matchAll(/@(?:compute|vertex|fragment)\b[^{]*?\bfn (\w+)/g)) {
      const bound = (source: string) =>
        shake(source, entry).bindings.map((b) => [b.name, b.binding]);
      expect(short, name).toMatch(new RegExp(`\\bfn ${entry}\\(`));
      expect(bound(short), `${name}, ${entry}`).toEqual(bound(code));
      // Splashes only borrow from the spray.
      if (name === 'splashShader' && entry === 'sprayVertex') continue;
      expect(await errors(shake(short, entry).code), `${name}, ${entry}`).toEqual([]);
    }
  }
  // Without what is rare, there is less to it.
  const everything = (code = '') => code.match(/EVERYTHING ?= ?(\w+)/)?.[1];
  expect(everything(built['surfaceShader 0'])).toBe('true');
  expect(everything(built['plainSurfaceShader 0'])).toBe('false');
});
