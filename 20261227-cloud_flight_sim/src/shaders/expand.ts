/** What the shaders of the built page have capitals for: A for the first word, and A1 for the first after Z. */
export const WORDS =
  'let vec3f smoothstep return vec2f f32 var vec4f textureSampleLevel max mix select normalize length dot location abs global_invocation_id saturate min exp sqrt vec2i u32 builtin struct continue for workgroup_size sin interpolate textureLoad clamp position step array floor texture_2d textureStore fract const i32 textureDimensions storage fragment else vec3u distance vertex_index compute vec2u'.split(
    ' ',
  );

/** Names of variables in the order in which a function declares them: a to z, a1 and so on. */
export const localName = (n: number) => (10 + (n % 26)).toString(36) + (Math.floor(n / 26) || '');

/**
 * Writes out a shader of the built page, from which `abridge` in tools/wgsl.ts has left out the names of parameters
 * and variables where they are declared, as each takes the first name that is not in use there. It has also put
 * capitals for the words above. Nothing else needs this, as shaders are plain WGSL until then.
 */
export function expand(code: string) {
  let visible = 0;
  const outside: number[] = [];
  return code
    .replace(
      /\b([A-Z])(\d?)\b/g,
      (_, letter, rest) => WORDS[Number.parseInt(letter, 36) - 10 + 26 * rest] ?? '',
    )
    .replace(/\bfn \w+\([^{]*|[{}]|\b(?:let|var|const)(?=[=:])/g, (part) => {
      if (part === '{') outside.push(visible);
      else if (part === '}') visible = outside.pop() ?? 0;
      else if (part.startsWith('fn')) {
        visible = 0;
        return part.replace(/:/g, () => `${localName(visible++)}:`);
      } else return `${part} ${localName(visible++)}`;
      return part;
    });
}
