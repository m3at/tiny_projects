/** Removes what WGSL does not need. A `-` or `+` keeps its spaces, as `a - -b` depends on them. */
export function minifyWgsl(code: string) {
  return code
    .replace(/\/\/.*$/gm, '')
    .replace(/\s+/g, ' ')
    .replace(/ ?(->|[{}()[\]<>;:,=*/&|!?]) ?/g, '$1')
    .replace(/(\d\.)0+(?![\de])/g, '$1')
    .replace(/(?<![\w.])0(\.\d)/g, '$1')
    .trim();
}

// Neither numbers such as `2u` nor attributes such as `@size`.
const WORD = /(?<![\w@])[A-Za-z_]\w*/g;
/** The same, without what follows a dot or is inside an attribute. */
const NAME = /@\w+(?:\([^)]*\))?|(?<![\w.])[A-Za-z_]\w*/g;
const ATTRIBUTES = String.raw`(?:@\w+(?:\([^)]*\))? ?)*`;
const LOCAL = /\b(?:let|const|var(?:<[^>]*>)?) (\w+)/g;
const PARAMETER = new RegExp(`[(,]${ATTRIBUTES}(\\w+):`, 'g');
const GLOBAL = new RegExp(
  `^${ATTRIBUTES}(?:fn|struct|alias|const|override|var(?:<[^>]*>)?) ?(\\w+)`,
);
const FIELD = new RegExp(`[{,]${ATTRIBUTES}(\\w+):((?:<[^>]*>|[^,<}])+)`, 'g');
const CALL = /(?<![\w.@])(\w+)\(/g;

const LETTERS = [...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'];
const SHORT = [...LETTERS, ...LETTERS.flatMap((a) => LETTERS.map((b) => a + b))].filter(
  (name) => !['as', 'do', 'fn', 'if', 'of'].includes(name),
);

const matches = (code: string, pattern: RegExp) =>
  [...code.matchAll(pattern)].map(([, name = '']) => name);
const words = (code: string) => code.match(WORD) ?? [];

/** The top-level declarations of minified code. */
function declarations(code: string) {
  const found: string[] = [];
  let [start, depth] = [0, 0];
  for (const { 0: mark, index } of code.matchAll(/[{};]/g)) {
    depth += Number(mark === '{') - Number(mark === '}');
    if (depth > 0) continue;
    found.push(code.slice(start, index + 1));
    start = index + 1;
  }
  return found;
}

/** Every function names its own variables a, b and so on, but nothing like what else it uses. */
function shortenLocals(declaration: string, globals: Set<string>) {
  if (!/\bfn \w+\(/.test(declaration.split('{', 1)[0] ?? '')) return declaration;
  const head = declaration.slice(0, declaration.indexOf('{'));
  const declared = new Set([...matches(head, PARAMETER), ...matches(declaration, LOCAL)]);
  // Some have the name of a built-in function that is called nearby.
  for (const name of [...globals, ...matches(declaration, CALL)]) declared.delete(name);
  const used = new Set(declaration.match(NAME));
  const names = used.intersection(declared);
  const others = used.difference(declared).union(globals);
  const free = SHORT.filter((name) => !others.has(name));
  const short = new Map([...names].map((name, i) => [name, free[i] ?? name]));
  return declaration.replace(NAME, (name) => short.get(name) ?? name);
}

/** Words of `code` that have to stay, as scripts or WGSL itself know them. */
function fixedNames(code: string, globals: Set<string>) {
  const fixed = new Set([
    ...matches(code, /@\w+\(([^)]*)\)/g).flatMap(words),
    ...matches(code, /\b(?:var|texture_storage_\w+)<([^>]*)>/g).flatMap(words),
    ...matches(code, /@binding\(\d+\) ?var(?:<[^>]*>)? ?(\w+)/g),
    ...matches(code, CALL).filter((name) => !globals.has(name)),
  ]);
  // Scripts fill the fields of uniforms by name.
  const structs = new Map(
    [...code.matchAll(/\bstruct (\w+)(\{[^}]*\})/g)].map(([, name = '', body = '']) => [
      name,
      body,
    ]),
  );
  const keepFields = (type: string) => {
    for (const body of words(type).map((name) => structs.get(name))) {
      for (const [, field = '', of = ''] of body?.matchAll(FIELD) ?? []) {
        fixed.add(field);
        keepFields(of);
      }
    }
  };
  matches(code, /var<uniform> ?\w+:([^;]+)/g).forEach(keepFields);
  return fixed;
}

/**
 * Shortens all shaders of the app, given by file name, together. A name that several of them share gets the same
 * short one everywhere, so they still fit together. Whatever is in `kept` stays.
 */
export function shortenShaders(shaders: Record<string, string>, kept: Iterable<string>) {
  const split = Object.entries(shaders).map(
    ([file, code]) => [file, declarations(minifyWgsl(code))] as const,
  );
  const globals = new Set(
    split.flatMap(([, parts]) => parts.flatMap((part) => part.match(GLOBAL)?.[1] ?? [])),
  );
  const local = split.map(
    ([file, parts]) => [file, parts.map((part) => shortenLocals(part, globals)).join('')] as const,
  );

  const all = local.map(([, code]) => code).join('\n');
  const uses = new Map<string, number>();
  for (const word of words(all)) uses.set(word, (uses.get(word) ?? 0) + 1);
  const fields = matches(all, FIELD);
  const renamed = new Set([...globals, ...fields])
    .difference(fixedNames(all, globals))
    .difference(new Set(kept));
  const free = SHORT.filter((name) => !uses.has(name));
  const short = new Map(
    [...renamed]
      // Shorter ones gain nothing, and might be the components of a vector.
      .filter((name) => name.length > 2 && !/^[rgbaxyzw]+$/.test(name))
      .sort((a, b) => (uses.get(b) ?? 0) - (uses.get(a) ?? 0))
      .map((name, i) => [name, free[i] ?? name]),
  );
  return Object.fromEntries(
    local.map(([file, code]) => [file, code.replace(WORD, (word) => short.get(word) ?? word)]),
  );
}
