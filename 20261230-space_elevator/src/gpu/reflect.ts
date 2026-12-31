/** `type` is that of the variable, preceded by its address space, if it has one. */
export type Binding = { name: string; binding: number; type: string };

type Declaration = { source: string; name: string; uses: string[]; bound?: Binding };

/** Splits a module into its top-level declarations, and numbers the resources among them. */
function declarations(source: string): Declaration[] {
  const found: Declaration[] = [];
  const code = source.replace(/\/\/.*$/gm, '');
  let bindings = 0;
  let start = 0;
  let depth = 0;
  for (const { 0: mark, index } of code.matchAll(/[{};]/g)) {
    if (mark === '{') depth++;
    if (mark === '}') depth--;
    if (depth > 0) continue;
    const text = code.slice(start, index + 1).trim();
    start = index + 1;
    const [, name] =
      text.match(/\b(?:(?:fn|struct|alias|const|override|var)\s|var<[^>]*>)\s*(\w+)/) ?? [];
    if (!name) continue;
    const [, space = '', type] =
      text.match(/^var(<(?:uniform|storage)[^>]*>)?\s*\w+\s*:\s*([^;]+)/) ?? [];
    const bound = type ? { name, binding: bindings++, type: space + type } : undefined;
    // Struct members may share their name with a function; only their types are references.
    const body = text.startsWith('struct') ? text.replace(/\w+\s*:/g, '') : text;
    found.push({
      source: bound ? `@group(0) @binding(${bound.binding}) ${text}` : text,
      name,
      uses: body.match(/(?<![\w.])[A-Za-z_]\w*/g) ?? [],
      ...(bound && { bound }),
    });
  }
  return found;
}

/**
 * Reduces a module to what one entry point needs, which spares the browser from processing helpers
 * that a pipeline shares a file with but never calls. The remaining bindings are also exactly those
 * that `layout: 'auto'` expects, as it drops everything unused.
 */
export function shake(source: string, entryPoint: string): { code: string; bindings: Binding[] } {
  const all = declarations(source);
  const byName = new Map(all.map((d) => [d.name, d]));
  const kept = new Set<Declaration>();
  const visit = (name: string) => {
    const declaration = byName.get(name);
    if (!declaration || kept.has(declaration)) return;
    kept.add(declaration);
    declaration.uses.forEach(visit);
  };
  visit(entryPoint);
  const used = all.filter((d) => kept.has(d));
  return {
    code: used.map((d) => d.source).join('\n'),
    bindings: used.flatMap(({ bound }) => bound ?? []),
  };
}
