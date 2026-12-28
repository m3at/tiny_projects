import { lerp } from '../math.ts';
import { element } from './ui.ts';

/** Milliseconds from one look at the progress to the next. */
const LOOK = 100;
/** Share of the way still to go by which the line runs ahead, since a busy browser brings no news. */
const AHEAD = 0.12;
/** Milliseconds after which it can be seen, and in which the line covers what is left at the end. */
const SEEN = 1000;
const FINISH = 400;

/**
 * Shows how far the shaders are. While they compile, scripts and layout may stand still for seconds, so all that
 * moves are transitions and animations of what the browser moves without them, and the line sets out for a bit
 * more than is done. The style sheet lets it appear late enough not to flash by when everything is ready at once.
 */
export function followLoading() {
  const box = element('loading');
  const line = box.querySelector('i') as HTMLElement;
  const begun = performance.now();
  let progress = () => 0;
  const look = () => {
    line.style.transform = `scaleX(${lerp(progress(), 1, AHEAD).toFixed(3)})`;
  };
  // Where the line starts has to be known before it moves.
  line.getBoundingClientRect();
  look();
  const timer = setInterval(look, LOOK);
  return {
    /** Takes the share that is done from here on, which only grows. */
    follow(share: () => number) {
      progress = share;
    },
    /** Resolves once the line is complete, or at once if there was no time to see it. */
    async finish() {
      clearInterval(timer);
      line.style.transform = '';
      box.classList.add('done');
      if (performance.now() - begun < SEEN) return;
      await new Promise((resolve) => setTimeout(resolve, FINISH));
    },
    leave() {
      clearInterval(timer);
      box.classList.add('gone');
    },
  };
}
