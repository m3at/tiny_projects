import type { AircraftModel } from '../sim/airframe.ts';

export const WEATHER = {
  clear: { coverage: 0.36, storm: 0, cirrus: 0.35, wind: 5, tempest: 0 },
  fair: { coverage: 0.55, storm: 0, cirrus: 0.5, wind: 8, tempest: 0 },
  towering: { coverage: 0.66, storm: 0.55, cirrus: 0.6, wind: 10, tempest: 0 },
  broken: { coverage: 0.88, storm: 0.15, cirrus: 0.75, wind: 13, tempest: 0 },
  tempest: { coverage: 0.52, storm: 0.3, cirrus: 0.2, wind: 15, tempest: 1 },
} as const;
export type Weather = keyof typeof WEATHER;

/** Internal resolution relative to CSS pixels; auto starts there and adapts to the GPU. */
export const DETAIL_SCALE = { auto: 1, high: 1.4 } as const;

/** The settings that are a choice between named options, with their labels. */
export const OPTIONS = {
  aircraft: { propeller: 'Trainer', seaplane: 'Seaplane', scooper: 'Scooper', jet: 'Fighter' },
  assist: { on: 'On', off: 'Off' },
  weather: {
    clear: 'Clear',
    fair: 'Fair',
    towering: 'Towering',
    broken: 'Broken',
    tempest: 'Storm',
  },
  clock: { running: 'Running', stopped: 'Stopped' },
  sound: { off: 'Off', on: 'On' },
  detail: { auto: 'Auto', high: 'High' },
} as const satisfies {
  aircraft: Record<AircraftModel, string>;
  weather: Record<Weather, string>;
  detail: Record<keyof typeof DETAIL_SCALE, string>;
} & Record<string, Record<string, string>>;

export type Choice = keyof typeof OPTIONS;
export const CHOICES = Object.keys(OPTIONS) as Choice[];

export type Settings = { [K in Choice]: keyof (typeof OPTIONS)[K] } & {
  /** Local solar time in hours. */
  hour: number;
};

/** The label of a setting's current option. */
export const labelOf = (settings: Settings, name: Choice) =>
  (OPTIONS[name] as Record<string, string>)[settings[name]] ?? '';

export const HOURS = { min: 0, max: 24 } as const;

export const defaults: Settings = {
  hour: 5.7,
  aircraft: 'propeller',
  assist: 'on',
  weather: 'broken',
  clock: 'running',
  sound: 'on',
  detail: 'auto',
};

/** Defaults overridden by whatever is valid in a query string. */
export function parseSettings(query: string): Settings {
  const given = new URLSearchParams(query);
  const hour = Number.parseFloat(given.get('hour') ?? '');
  const chosen = CHOICES.flatMap((name) => {
    const value = given.get(name) ?? '';
    return Object.hasOwn(OPTIONS[name], value) ? [[name, value]] : [];
  });
  return {
    ...defaults,
    ...Object.fromEntries(chosen),
    ...(hour >= HOURS.min && hour < HOURS.max && { hour }),
  };
}

/** Query string for the settings that differ from the defaults, so that a flight survives a reload and can be shared. */
export function formatSettings(settings: Settings): string {
  const query = new URLSearchParams();
  for (const name of CHOICES) {
    if (settings[name] !== defaults[name]) query.set(name, settings[name]);
  }
  if (settings.hour !== defaults.hour) {
    // Rounding may lead to midnight.
    query.set('hour', (Number(settings.hour.toFixed(2)) % HOURS.max).toFixed(2));
  }
  return query.size ? `?${query}` : '';
}

export function formatHour(hour: number): string {
  const minutes = Math.round(hour * 60) % 1440;
  return `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
}
