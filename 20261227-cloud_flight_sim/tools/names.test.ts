import { globSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { type Node, SyntaxKind } from 'typescript/ast';
import {
  isBindingElement,
  isObjectBindingPattern,
  isObjectLiteralExpression,
  isPropertyAccessExpression,
  isSpreadAssignment,
} from 'typescript/ast/is';
import { API, type Checker } from 'typescript/sync';
import { expect, test } from 'vitest';
import { quotedWords, shortenProperties, WORD, webNames } from './names.ts';

test('own names get short together with the shaders, and all others stay', () => {
  const shader = 'struct U{strength:f32,step:f32}var<uniform>u:U;@compute fn main(){u.strength;}';
  const script = `
    const shader = "${shader}";
    class Lamp { strength = 1; #own = 2; dim({ strength, tint = 3 }) { return this.strength * tint; } }
    const lamp = new Lamp(), key = 'chosen', material = { Metal: 3, step: 4 };
    lamp.dim({ strength: 5, tint: 6 });
    const { tint } = { tint, [key]: 7, chosen: 8, listed: 9 };
    lamp.addEventListener('strengthen', () => \`METALLIC \${material.Metal}\`);
    lamp.say('All dim, at last.');
    start(shader, 'main').main();`;
  const names = { shaders: new Set([shader]), shared: new Set(['strength']) };
  const entries = new Set(['main']);
  const kept = new Set(['listed', ...webNames()]);
  expect(shortenProperties(script, { ...names, entries, kept })).toBe(`
    const shader = "struct U{aa:f32,step:f32}var<uniform>u:U;@compute fn af(){u.aa;}";
    class Lamp { aa = 1; #own = 2; ab({ aa:strength, ac:tint = 3 }) { return this.aa * tint; } }
    const lamp = new Lamp(), key = 'chosen', material = { ad: 3, step: 4 };
    lamp.ab({ aa: 5, ac: 6 });
    const { ac:tint } = { ac:tint, [key]: 7, chosen: 8, listed: 9 };
    lamp.addEventListener('strengthen', () => \`METALLIC \${material.ad}\`);
    lamp.ae('All dim, at last.');
    start(shader, 'af').af();`);
  const unused = { ...names, entries: new Set(['other']), kept };
  expect(() => shortenProperties(script, unused)).toThrow(
    'nothing asks for the entry point "other"',
  );
});

test('whatever the app takes from the language and the web keeps its name', () => {
  using api = new API();
  const snapshot = api.createSnapshot({ openProjects: [resolve('tsconfig.json')] });
  const [project] = snapshot.getProjects();
  if (!project) throw new Error('no project');
  const { program, checker } = project;
  const foreign = new Set<string>();
  /** What a string that comes from elsewhere, such as the name of a key, might look up. */
  const listed = new Set<string>();
  const note = (name: string, symbol: ReturnType<Checker['getPropertyOfType']>) => {
    const own = (path: string) =>
      // Vite puts values in place of its own.
      !path.includes('/node_modules/') || path.includes('/node_modules/vite/');
    if (symbol?.declarations.some(({ path }) => !own(path))) foreign.add(name);
  };
  const visit = (node: Node) => {
    if (isPropertyAccessExpression(node)) {
      note(node.name.text, checker.getSymbolAtLocation(node.name));
    } else if (isObjectBindingPattern(node) || isObjectLiteralExpression(node)) {
      const pattern = isObjectBindingPattern(node);
      const type = pattern ? checker.getTypeAtLocation(node) : checker.getContextualType(node);
      // With `satisfies`, the names stay part of the type, so no other string can look anything up.
      const byString =
        type &&
        node.parent.kind !== SyntaxKind.SatisfiesExpression &&
        node.parent.parent.kind !== SyntaxKind.SatisfiesExpression &&
        checker.getIndexInfosOfType(type).length > 0;
      for (const part of pattern ? node.elements : node.properties) {
        if (isSpreadAssignment(part)) continue;
        const name = (isBindingElement(part) && part.propertyName) || part.name;
        if (type && name?.kind === SyntaxKind.Identifier) {
          // The very shortest are not worth a change.
          if (byString && name.getText().length > 2) listed.add(name.getText());
          // What may be left out, or be something else as well, has a property only in one of its types.
          for (const one of type.isUnionType() ? type.getTypes() : [type])
            note(name.getText(), checker.getPropertyOfType(one, name.getText()));
        }
      }
    }
    node.forEachChild(visit);
  };
  const files = globSync('src/**/*.ts', { exclude: ['**/*.test.ts'] });
  for (const file of files) {
    const source = program.getSourceFile(resolve(file));
    if (source) visit(source);
  }
  expect(foreign.size).toBeGreaterThan(200);
  expect(foreign.difference(new Set(webNames()))).toEqual(new Set());

  const inShaders = globSync('src/shaders/*.wgsl').flatMap(
    (file) => readFileSync(file, 'utf8').match(WORD) ?? [],
  );
  const quoted = files.flatMap((file) => quotedWords(readFileSync(file, 'utf8')));
  const safe = new Set([...inShaders, ...quoted, ...webNames()]);
  expect(listed.size).toBeGreaterThan(50);
  // Whoever fails here had better use a Map, whose keys are in quotes.
  expect(listed.difference(safe)).toEqual(new Set());
});
