import * as T from 'three'
import { coastSpan, type MeshData } from './geo'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
export type Piece = { group: T.Group; lines: Float32Array; paint: T.ShaderMaterial; edge: LineMaterial }
const attr = (arr: Float32Array) => new T.BufferAttribute(arr, 3)
const landVertex = `
varying vec3 norm,land;
void main(){
  land=position;
  norm=normalMatrix*normal;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`

// Separate ink, foliage and snow impressions. Quantise the directional light
// while leaving the elevation washes continuous between colour stops.
const landFragment = `
varying vec3 norm,land;
uniform vec4 highlight;
uniform vec3 wave;
void main(){
  vec3 n=normalize(norm);
  float l=dot(n,normalize(vec3(-.68,.84,.84)));
  float ink=mix(l,floor(l*4.+.5)/4.,.82);
  float h=(land.z-.16)/.172;
  float dusk=.5+.28*sin(land.x*1.8+land.y*2.1)+.22*cos(land.y*4.6-land.x*1.7);
  vec3 wheat=mix(vec3(.60,.72,.53),vec3(.85,.715,.47),dusk);
  vec3 hill=mix(vec3(.31,.59,.48),vec3(.77,.47,.255),smoothstep(.52,.92,dusk));
  vec3 wash=mix(wheat,hill,smoothstep(.005,.24,h));
  wash=mix(wash,vec3(.16,.43,.39),smoothstep(.22,.56,h));
  wash=mix(wash,vec3(.22,.37,.50),smoothstep(.6,1.3,h));
  float snow=smoothstep(1.3,1.85,h+ink*.38);
  wash=mix(wash,vec3(1.,.95,.81),snow);
  vec3 shadow=mix(vec3(.09,.21,.29),vec3(.37,.54,.66),snow);
  vec3 terrain=mix(shadow,wash,smoothstep(-.44,.68,ink));
  terrain+=vec3(.105,.055,.015)*smoothstep(.57,1.,ink);
  // A dark key line where the slope turns away from the viewer.
  terrain*=1.-.57*(1.-smoothstep(.07,.31,n.z));
  float grain=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
  terrain+=(grain-.5)*.043;
  vec3 signal=highlight.rgb*(.78+.28*ink);
  vec3 color=mix(terrain,signal,highlight.a);
  if(wave.z>0.){
    float front=distance(land.xy,wave.xy)-wave.z;
    float flash=1.-smoothstep(.0,.18,abs(front));
    color=mix(color,vec3(1.,.93,.65),flash*.69);
  }
  gl_FragColor=vec4(color,1.);
}`

// Small stands of conifers share one mesh, instanced at terrain height.
const tree = new T.LatheGeometry(
  [
    [0.032, 0],
    [0.032, 0.26],
    [0.23, 0.24],
    [0.13, 0.48],
    [0.19, 0.46],
    [0.085, 0.69],
    [0.134, 0.67],
    [0, 1],
  ].map(([r, h]) => new T.Vector2(r, h)),
  6,
).rotateX(Math.PI / 2)
const needles = new T.MeshLambertMaterial({ color: 0x26534b })
function forest(roots: Float32Array) {
  const grove = new T.InstancedMesh(tree, needles, roots.length / 4)
  const matrix = new T.Matrix4()
  for (let i = 0; i < roots.length; i += 4) {
    const h = roots[i + 3]
    matrix.makeScale(h, h, h).setPosition(roots[i], roots[i + 1], roots[i + 2] - 0.016)
    grove.setMatrixAt(i / 4, matrix)
  }
  return grove
}
const cliffs = new T.ShaderMaterial({
  side: T.DoubleSide,
  vertexShader: landVertex,
  fragmentShader: `varying vec3 norm,land;
    void main(){
      float bevel=step(.02,land.z)-step(.042,land.z);
      vec3 c=mix(vec3(.09,.14,.21),vec3(.41,.28,.21),smoothstep(.04,.16,land.z));
      gl_FragColor=vec4((c+vec3(.35,.21,.09)*bevel)*(.83-.22*normalize(norm).x),1.);
    }`,
})
export function piece(m: MeshData) {
  const g = new T.BufferGeometry()
  g.setAttribute('position', attr(m.vertices))
  g.setIndex(new T.BufferAttribute(m.indices, 1))
  g.computeVertexNormals()
  const paint = new T.ShaderMaterial({
    vertexShader: landVertex,
    fragmentShader: landFragment,
    uniforms: { highlight: { value: new T.Vector4() }, wave: { value: new T.Vector3() } },
    polygonOffset: true,
    polygonOffsetUnits: 2,
    polygonOffsetFactor: 1,
  })
  const top = new T.Mesh(g, paint)
  const walls = new T.BufferGeometry().setAttribute('position', attr(m.walls))
  walls.computeVertexNormals()
  const sides = new T.Mesh(walls, cliffs)
  const edge = new LineMaterial({ color: 0xffedc4, linewidth: 1.32, alphaToCoverage: true })
  const outline = new LineSegments2(new LineSegmentsGeometry().setPositions(m.lines), edge)
  const group = new T.Group()
  group.add(top, sides, outline)
  if (m.grove.length) group.add(forest(m.grove))
  return { lines: m.lines, paint, edge, group }
}

export function shore(data: Uint8Array<ArrayBuffer>) {
  const n = Math.sqrt(data.length)
  const map = new T.DataTexture(data, n, n, T.RedFormat)
  map.magFilter = map.minFilter = T.LinearFilter
  map.needsUpdate = true
  return new T.Mesh(
    new T.PlaneGeometry(coastSpan, coastSpan),
    new T.ShaderMaterial({
      uniforms: { coast: { value: map } },
      transparent: true,
      depthWrite: false,
      vertexShader: `varying vec2 p;
      void main(){p=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `uniform sampler2D coast;
    varying vec2 p;
    void main(){
      float ripple=.0006*sin(p.x*530.+p.y*370.)+.0004*sin(p.y*918.);
      float d=texture2D(coast,p+ripple).r;
      if(d>.995)discard;
      float shadow=texture2D(coast,p+vec2(-.002,.006)).r;
      float cut=exp(-shadow*15.)*.85;
      float wash=exp(-d*4.)*.64;
      float band=sqrt(d)*4.7;
      float line=abs(fract(band)-.5);
      float crest=(1.-smoothstep(.008,.03+fwidth(band)*.65,line))*.53*(1.-d);
      float foam=wash+crest;
      vec3 pigment=mix(vec3(.13,.65,.65),vec3(.86,.90,.73),crest*1.7);
      gl_FragColor=vec4(mix(pigment,vec3(.015,.06,.15),cut),max(cut,foam));
    }`,
    }),
  )
}
