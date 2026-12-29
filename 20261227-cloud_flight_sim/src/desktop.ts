import { DesktopInterface } from './app/desktop-ui.ts';
import { Input } from './app/input.ts';
import { parseSettings } from './app/settings.ts';
import { launch, type PageCommand } from './game.ts';
import { DESKTOP } from './render/quality.ts';
import { MODELS } from './sim/airframe.ts';

const settings = parseSettings(location.search);
const ui = new DesktopInterface(settings);
const input = new Input(ui.canvas);

function run(command: PageCommand) {
  switch (command) {
    case 'aircraft':
      ui.choose(
        'aircraft',
        MODELS[(MODELS.indexOf(settings.aircraft) + 1) % MODELS.length] ?? 'propeller',
      );
      break;
    case 'assist':
      ui.choose('assist', settings.assist === 'on' ? 'off' : 'on');
      break;
    case 'hide':
      ui.toggleBare();
      break;
    case 'panel':
      ui.togglePanel();
      if (ui.panelOpen && input.source === 'gamepad') ui.focusFirstRow();
      break;
    case 'close':
      ui.togglePanel(false);
      break;
    default:
      ui.choose('weather', command);
  }
}
input.onButton = (button) => ui.navigate(button);
input.onConnection = (state) => {
  if (state === 'lost') input.onCommand('lost');
  else ui.say('Controller not recognised. Keys still work.', 5000);
};

// iPads always ask for the page for computers, and other phones and tablets may do so.
if (matchMedia('(pointer: coarse)').matches) location.replace(`mobile.html${location.search}`);
else {
  launch({
    ...{ settings, quality: DESKTOP, ui, input, run },
    advice: 'Update your browser, then reload.',
  });
}
