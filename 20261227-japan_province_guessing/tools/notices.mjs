import { readFile, writeFile } from 'node:fs/promises'
const packages = [
  'three',
  'lucide',
  'polylabel',
  'tinyqueue',
  'delaunator',
  'robust-predicates',
  '@fontsource-variable/dm-sans',
  '@fontsource-variable/fraunces',
]
const notices = await Promise.all(
  packages.map(async (pkg) => {
    const license = await readFile('node_modules/' + pkg + '/LICENSE', 'utf8')
    return pkg + '\n\n' + license
  }),
)
await writeFile('dist/licenses.txt', notices.join('\n\n'))
