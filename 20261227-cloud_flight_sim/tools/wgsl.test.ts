import { globSync, readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { runnerImport } from 'vite';
import { expect, test } from 'vitest';
import { create, globals } from 'webgpu';
import { PANELS } from '../src/cockpit/panels.ts';
import { shake } from '../src/gpu/reflect.ts';
import { networkWgsl } from '../src/model/network.ts';
import { expand } from '../src/shaders/expand.ts';
import * as plain from '../src/shaders/index.ts';
import { singlePage } from './single-page.ts';
import { abridge, foldShaders, shortenShaders } from './wgsl.ts';

const TOKEN = /[A-Za-z_]\w*|\d*\.?\d[\w.]*|->|&&|\|\||<<|>>|\+\+|--|[-+*/%&|^=!<>]=|\S/g;
/** Without comments, and commas at the end of lists. */
const tokens = (code: string) =>
  code
    .replace(/\/\/.*$/gm, '')
    .match(TOKEN)
    ?.filter((t, i, all) => t !== ',' || !/[)}\]]/.test(all[i + 1] ?? '')) ?? [];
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
      'struct aa{width:f32}struct ab{inner:aa,strength:f32}struct ac{width:f32,ae:f32}' +
      'var<uniform>uniforms:ab;fn ad(a:f32,b:f32)->f32{return a-b;}',
    'b.wgsl':
      '@compute @workgroup_size(8,8)fn main(@builtin(global_invocation_id)a:vec3u)' +
      '{let b=ad(uniforms.strength,uniforms.inner.width);var c=ac(b,.50);' +
      'if(length(vec2f(b))>1){c.ae=f32(a.x);}}',
  });
});

test('variables get names by their place, and what they are made of keeps its own', () => {
  const code =
    'var tile: vec2f; fn edge(x: f32) -> f32 { return x; } fn one(edge: f32) -> f32 { let tile = edge; return tile; }' +
    'fn two(x: f32) -> f32 { let edge = edge(x); return edge; }';
  expect(shortenShaders({ 'a.wgsl': code }, []).shaders['a.wgsl']).toBe(
    'var tile:vec2f;fn aa(a:f32)->f32{return a;}fn ab(a:f32)->f32{let b=a;return b;}' +
      'fn ac(a:f32)->f32{let b=aa(a);return b;}',
  );
});

test('the page can put back whatever the build leaves out of a shader', () => {
  const compact = (code: string) => {
    const short = shortenShaders({ 'a.wgsl': code }, ['main']).shaders['a.wgsl'] ?? '';
    const abridged = abridge(short);
    expect(expand(abridged)).toBe(short);
    return { short, abridged };
  };
  for (const file of globSync('src/shaders/*.wgsl')) {
    const { short, abridged } = compact(readFileSync(file, 'utf8'));
    expect(abridged.length, file).toBeLessThan(short.length);
  }
  // Names like the abbreviations, in all places, and variables that hide others or end with their block.
  const { short, abridged } = compact(`
    const A = 1e-3; const B1 = 0x1F; // let C = 2;
    struct S { @location(0) V: f32, @align(16) max: f32, length: vec3f }
    fn main(@builtin(position) A1: vec4f, @location(1) @interpolate(flat) max: u32) -> @location(0) vec4f {
      var Z9: array<vec4f, 2>;
      for (var i = 0; i < 2; i++) { let a = A1.x * 1e5; let A = A + a; Z9[i] = vec4f(A); }
      for (var i = 0; i < 2; i++) { let length = length(A1) - 1.5e-3; Z9[i].x = length; }
      var s: S; s.V = A; s.max = f32(max + 7u); s.length = vec3f(s.V);
      switch max { case 1u: { let a = 1; } default: {} }
      let A1 = Z9[1] + s.length.x;
      return A1 * f32(B1);
    }`);
  expect(abridged).not.toMatch(/\b(?:let|vec3f|array)\b/);
  expect(short).toMatch(
    /fn main\(@builtin\(position\)a:vec4f,@location\(1\)@interpolate\(flat\)b:u32\)/,
  );
  expect(short).toMatch(
    /for\(var d=0;d<2;d\+\+\)\{let e=a\.x\*1e5;let f=\w\w\+e;c\[d\]=vec4f\(f\);\}/,
  );
  expect(short).toMatch(/for\(var e=0;e<2;e\+\+\)\{let f=length\(a\)-1\.5e-3;c\[e\]\.x=f;\}/);
  expect(() => shortenShaders({ 'a.wgsl': 'const a1 = 2;' }, [])).toThrow('"a1"');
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
    shortenShaders({ 'a.wgsl': `fn main(p: f32) -> f32 { return ${expression}; }` }, ['main'])
      .shaders['a.wgsl']?.match(/return(.*);/)?.[1]
      ?.trim();
  expect(short('g(2.0, p + 1.0) * (1.0 - p)')).toBe('g(2,a+1)*(1-a)');
  expect(short('(8 - 1.0) / 2.0')).toBe('(8-1.)/2.');
  expect(short('1.0 - 0.5 * (p - 2.0)')).toBe('1-.5*(a-2)');
  expect(short('max(1.0, 3.0) / 2.0')).toBe('max(1,3)/2.');
  expect(short('p * 2.0 / 3.0')).toBe('a*2/3.');
  expect(short('p / 2.0 + 1.0 / 3.0')).toBe('a/2+1./3.');
  expect(short('bitcast<f32>(bitcast<u32>(1.0))')).toBe('bitcast<f32>(bitcast<u32>(1.))');
  expect(short('f32(u32(p) & 7u | 1u << 2u)')).toBe('f32(u32(a)&7|1u<<2u)');
  const constant = 'fn main() -> f32 { const whole = 5; return whole / 2.0; }';
  expect(shortenShaders({ 'a.wgsl': constant }, ['main']).shaders['a.wgsl']).toContain('a/2.');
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
  const device = await adapter?.requestDevice();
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
