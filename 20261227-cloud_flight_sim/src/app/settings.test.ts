import { expect, test } from 'vitest';
import { defaults, formatSettings, parseSettings } from './settings.ts';

test('a flight survives the round trip through the address', () => {
  const flight = { ...defaults, hour: 7.25, aircraft: 'jet', clock: 'stopped' } as const;
  expect(parseSettings(formatSettings(flight))).toEqual(flight);
  expect(formatSettings(defaults)).toBe('');
  expect(parseSettings(formatSettings({ ...defaults, hour: 23.997 })).hour).toBe(0);
});

test('nonsense in the address falls back to the defaults', () => {
  expect(parseSettings('?hour=99&weather=toString&detail=&sound=x')).toEqual(defaults);
});
