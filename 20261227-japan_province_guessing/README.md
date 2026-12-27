# Shima

An untimed quiz and interactive relief map of Japan’s 47 prefectures. Choose a prefecture name, capital, flag, 3D shape or highest point as the clue. Choose a region in Settings to practice locally, or choose All Japan for a national round. The question count adapts to the region. Missed, skipped and assisted questions are available for review at the end.

Click or tap a prefecture to answer. Drag to pan, scroll or pinch to zoom, and use the frame button to fit Japan. With the map focused, arrow keys cycle through prefectures in prefecture code order and Enter or Space selects one. Explore keeps the round available while you browse. The language menu includes Japanese readings.

## Local development

Use Node 24+ and a browser with WebGL 2.

```sh
npm install --no-package-lock
npm run dev
```

Build with `npm run build` and serve `dist/` from any static HTTP host. The game loads all terrain, fonts and flags locally. It stores language and round preferences in the browser.

## Firefox checks

```sh
npx playwright install firefox
npm test
```

By default, the test starts its own Vite server. To check the built game, run `npm run preview` and use the displayed URL for both commands.

```sh
TEST_URL=http://127.0.0.1:4173 npm test
TEST_URL=http://127.0.0.1:4173 npm run bench
```

The benchmark runs headless Firefox at 1440 × 900 with 1× and 2× device pixel ratios. It counts WebGL clears on the terrain and boat canvases during one idle second and 120 scripted zoom steps. It also times 500 pointer events and reports the 95th percentile animation frame interval. These measure browser activity and render submissions. GPU completion and display refresh can differ. The default target is the development server on port 5173.

## Map and sources

A worker samples the elevation texture, triangulates the land and computes distances from shore for the engraved wave lines. It transfers the buffers to the main thread. Three.js draws the terrain on demand. The 3D sailboats share the terrain camera and animate on their own canvas. They pause offscreen and respect the system’s reduced motion setting.

The land colours, snow and conifers are decorative. Elevations are exaggerated, some outlying islands are omitted and Okinawa appears in an enlarged inset. The compass indicates north as the orientation adapts to the viewport.

Run `uv run tools/geo.py` to rebuild the two map assets from their sources. See [map credits](public/geo.txt) and [atlas and flag credits](public/data.txt). The build writes dependency notices to `dist/licenses.txt`.
