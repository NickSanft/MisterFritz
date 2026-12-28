/** The study's shelves, in metres: how high over the floor the first is, how
 * many there are and how far apart, how thick a board is, and how wide a bay.
 * plate.ts builds them, and gold.ts stands things on them. */
export const SHELVES = { foot: 0.86, rows: 10, pitch: 0.37, board: 0.03, bay: 1.1 } as const;
