import { parseSettings } from './app/settings.ts';
import { TouchInput } from './app/touch-input.ts';
import { TouchInterface } from './app/touch-ui.ts';
import { launch } from './game.ts';
import { MOBILE } from './render/quality.ts';

const settings = { ...parseSettings(location.search), assist: 'on', detail: 'auto' } as const;
const ui = new TouchInterface(settings);
const input = new TouchInput(ui.canvas);
ui.onMenu = () => {
  input.release();
  input.onCommand('pause');
};

launch({
  ...{ settings, quality: MOBILE, ui, input },
  invite: () => ui.invite(),
  advice: 'Use Chrome on Android 12 or later,\nor Safari on iOS 26 or later.',
});
