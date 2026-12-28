import { SHORT } from './names.ts';

/** Removes what WGSL does not need. Next to another sign, a `-` or `+` keeps its spaces, as in `a - -b`. */
export function minifyWgsl(code: string) {
  return code
    .replace(/\/\/.*$/gm, '')
    .replace(/\s+/g, ' ')
    .replace(/ ?(->|[{}()[\]<>;:,=*/&|!?]) ?/g, '$1')
    .replace(/(?<![-+]) ?([-+]) ?(?![-+])/g, '$1')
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
const RESOURCE = /^var(?:<(?:uniform|storage)[^>]*>)? ?(\w+)/;
const FIELD = new RegExp(`[{,]${ATTRIBUTES}(\\w+):((?:<[^>]*>|[^,<}])+)`, 'g');
const CALL = /(?<![\w.@])(\w+)\(/g;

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

const usesOf = (name: string) => new RegExp(`(?<![\\w.@])${name}\\b`, 'g');

/** Puts an expression in the place of a name, in parentheses where an operator could tear it apart. */
function insert(value: string, before: string, after: string) {
  const alone = /(?:[(,[]|return |(?<![!<>=])=)$/.test(before) && /^[,;)\]]/.test(after);
  let outer = value;
  while (/[([]/.test(outer)) outer = outer.replace(/\([^()[\]]*\)|\[[^()[\]]*\]/g, '');
  // A comparison among arguments might pass for the types of a template.
  const whole = alone ? !/[<>]/.test(outer) : !/[-+*/%&|^!<>=]/.test(outer);
  return before + (whole ? value : `(${value})`) + after;
}

/** The end of the block that goes on at `start`. */
function blockEnd(code: string, start: number) {
  let depth = 0;
  for (const { 0: mark, index } of code.slice(start).matchAll(/[{}]/g)) {
    depth += mark === '{' ? 1 : -1;
    if (depth < 0) return start + index;
  }
  return code.length;
}

/** Whether statements only name values, none of which appears in `value`, so that it can be worked out after them. */
const passes = (statements: string[], value: string) =>
  statements.every((statement) => {
    const [, name = ''] = statement.match(/^(?:let|var) (\w+)[=:]/) ?? [];
    return name && !statement.includes('&') && !usesOf(name).test(value);
  });

/** Moves values that are used only once, by one of the next statements, to where that happens. */
function foldLets(declaration: string) {
  let code = declaration;
  // From the end, so that folded values can be folded themselves.
  for (const { 0: whole, 1: name = '', index } of [
    ...declaration.matchAll(/(?<=[;{}])let (\w+)=[^;]+;/g),
  ].reverse()) {
    const start = code.indexOf(';', index) + 1;
    const value = code.slice(index + whole.indexOf('=') + 1, start - 1);
    const end = blockEnd(code, start);
    const [use, another] = code.slice(start, end).matchAll(usesOf(name));
    if (!use || another) continue;
    const before = code.slice(start, start + use.index);
    const statements = before.split(';');
    // A loop would work it out again and again, and a block perhaps never.
    if (/[{}]/.test(before) || /^while/.test(statements.pop() ?? '')) continue;
    if (!passes(statements, value)) continue;
    // What a function gets a pointer to may change on the way.
    if (/[(,]&\w/.test(value + before)) continue;
    const after = code.slice(start + use.index + name.length);
    code = code.slice(0, index) + insert(value, before, after);
  }
  return code;
}

/** Not much longer than a name. */
const BRIEF_NUMBER = /^-?[\d.][\w.]{0,7}$/;

/** Puts constants that are plain numbers, or used only once, into the place of their names. */
function foldConstants(code: string, kept: Set<string>) {
  let folded = code;
  const declared = matches(code, LOCAL);
  for (const name of matches(code, /^const (\w+)=/gm)) {
    const [own = '', value = ''] = folded.match(new RegExp(`^const ${name}=(.*);\n`, 'm')) ?? [];
    // Shaders that are never used together may give the same name to different things.
    const ambiguous = declared.indexOf(name) !== declared.lastIndexOf(name);
    if (ambiguous || kept.has(name) || value.startsWith('array')) continue;
    const [first = '', ...rest] = folded.replace(own, '').split(usesOf(name));
    if (rest.length > 1 && !BRIEF_NUMBER.test(value)) continue;
    folded = rest.reduce((before, after) => insert(value, before, after), first);
  }
  return folded;
}

/** Works values into the expressions that use them, where that makes the code of all shaders shorter. */
export function foldShaders(shaders: Record<string, string>, kept: Iterable<string>) {
  const between = '\n#\n';
  const folded = foldConstants(
    Object.values(shaders)
      .map((code) => declarations(minifyWgsl(code)).map(foldLets).join('\n'))
      .join(between),
    new Set(kept),
  ).split(between);
  return Object.fromEntries(Object.keys(shaders).map((file, i) => [file, folded[i] ?? '']));
}

/**
 * Every function names its own variables a, b and so on, but nothing like what else it uses. They may share
 * their name with one of the `functions`, but not with any other of the `globals`.
 */
function shortenLocals(declaration: string, globals: Set<string>, functions: Set<string>) {
  if (!/\bfn \w+\(/.test(declaration.split('{', 1)[0] ?? '')) return declaration;
  const head = declaration.slice(0, declaration.indexOf('{'));
  const declared = new Set([...matches(head, PARAMETER), ...matches(declaration, LOCAL)]);
  // Some have the name of a built-in function that is called nearby.
  const called = matches(declaration, CALL);
  for (const name of [...globals.difference(functions), ...called]) declared.delete(name);
  const used = new Set(declaration.match(NAME));
  const names = used.intersection(declared);
  const others = used.difference(declared).union(globals);
  const free = SHORT.filter((name) => !others.has(name));
  const short = new Map([...names].map((name, i) => [name, free[i] ?? name]));
  return declaration.replace(NAME, (name) => short.get(name) ?? name);
}

/**
 * Leaves out the point of whole numbers that are arguments or next to a name or a bracket, for WGSL to convert them.
 * The first argument of `select`, `array` and `bitcast` keeps it, as it may be what decides their type, and so
 * does what is divided or next to another number: without any point, WGSL would drop the rest of a division.
 */
const dropPoints = (code: string) =>
  code
    .replace(/(?<=[(,]-?)(?<!(?:\b(?:select|array)|>)\(-?)(\d+)\.(?=[,)]|[-+*][A-Za-z(])/g, '$1')
    .replace(/(?<=(?:\b[A-Za-z_]\w*|\))[-+*])(\d+)\.(?![\w./])/g, '$1');

/** Words that WGSL itself knows, apart from its types. */
function builtIn(code: string, globals: Set<string>) {
  return new Set([
    ...matches(code, /@\w+\(([^)]*)\)/g).flatMap(words),
    ...matches(code, /\b(?:var|texture_storage_\w+)<([^>]*)>/g).flatMap(words),
    ...matches(code, CALL).filter((name) => !globals.has(name)),
  ]);
}

/** The names of all resources and of the fields of uniforms, by which scripts refer to them. */
function namesForScripts(parts: string[]) {
  const names = new Set(parts.flatMap((part) => part.match(RESOURCE)?.[1] ?? []));
  const structs = new Map(
    parts.flatMap((part) => {
      const [, name = '', body = ''] = part.match(/^struct (\w+)(\{.*\})/) ?? [];
      return name ? [[name, body] as const] : [];
    }),
  );
  const addFields = (type: string) => {
    for (const body of words(type).map((name) => structs.get(name))) {
      for (const [, field = '', of = ''] of body?.matchAll(FIELD) ?? []) {
        names.add(field);
        addFields(of);
      }
    }
  };
  for (const part of parts) addFields(part.match(/^var<uniform> ?\w+:([^;]+)/)?.[1] ?? '');
  return names;
}

/**
 * Shortens all shaders of the app, given by file name, together. A name that several of them share gets the same
 * short one everywhere, so they still fit together. Whatever is in `kept` stays, and so do the names that scripts
 * and shaders share, which are returned along with them, as are the entry points.
 */
export function shortenShaders(shaders: Record<string, string>, kept: Iterable<string>) {
  const split = Object.entries(shaders).map(
    ([file, code]) => [file, declarations(minifyWgsl(code))] as const,
  );
  const declared = split.flatMap(([, parts]) => parts);
  const globals = new Set(declared.flatMap((part) => part.match(GLOBAL)?.[1] ?? []));
  const functions = new Set(declared.flatMap((part) => part.match(/^[^{]*\bfn (\w+)/)?.[1] ?? []));
  const local = split.map(
    ([file, parts]) =>
      [file, parts.map((part) => shortenLocals(part, globals, functions)).join('')] as const,
  );

  const all = local.map(([, code]) => code).join('\n');
  const taken = new Set(words(all));
  const fields = matches(all, FIELD);
  const fixed = builtIn(all, globals);
  const shared = namesForScripts(declared).difference(fixed);
  const renamed = new Set([...globals, ...fields])
    .difference(fixed)
    .difference(shared)
    .difference(new Set(kept));
  const free = SHORT.filter((name) => !taken.has(name));
  const short = new Map(
    [...renamed]
      // Shorter ones gain nothing, and might be the components of a vector.
      .filter((name) => name.length > 2 && !/^[rgbaxyzw]+$/.test(name))
      .map((name, i) => [name, free[i] ?? name]),
  );
  const shortened = Object.fromEntries(
    local.map(([file, code]) => [
      file,
      dropPoints(code.replace(WORD, (word) => short.get(word) ?? word)),
    ]),
  );
  const entries = matches(all, /@(?:vertex|fragment|compute)[^{]*?fn (\w+)/g);
  return { shaders: shortened, shared, entries: new Set(entries) };
}
