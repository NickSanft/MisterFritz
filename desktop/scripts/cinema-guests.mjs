// Many pretend guests of the cinema at once, for scripts/try_cinema_clock.py:
// each has the page's own half of the clock (src/cinema/inStep.ts) with a
// pretend player, and a real socket to the cinema. They are all in here, so
// how far apart they are can be seen at one moment. Node runs the TypeScript
// as it is. On its input it is given one line of JSON: the guests, and what
// happens when; what it saw goes out as lines of JSON.
import { InStep, Line, RoomClock } from "../src/cinema/inStep.ts";
import { TestPlayer } from "../src/cinema/testPlayer.ts";

let asked = "";
for await (const some of process.stdin) asked += some;
const { guests, happens, seconds } = JSON.parse(asked);

const began = performance.now();
const at = () => (performance.now() - began) / 1000;
const between = ([from, to]) => from + Math.random() * (to - from);

const all = guests.map(({ url, headers, ahead, slow, jumps, ...ways }) => {
  const player = new TestPlayer({ ...ways, jumps: () => between(jumps) });
  const clock = new RoomClock(() => (performance.now() / 1000) * (1 + slow) + ahead);
  const it = { player, troubled: -Infinity, byes: [], opened: 0, film: null };
  const line = new Line(
    url, clock,
    {
      film: (film) => ((it.film = film), step.film(film)),
      open: () => (it.opened++, step.open()),
      lost: () => {},
      bye: (why) => it.byes.push(why),
    },
    (to) => new WebSocket(to, { headers }),
  );
  const step = new InStep(player, clock, (what) => line.say(what));
  return Object.assign(it, { line, step });
});

/** How far apart they are who had no trouble of their own for a while. */
function apart(calm = 25) {
  const there = all.filter((one) => at() - one.troubled > calm).map((one) => one.player.currentTime).sort((a, b) => a - b);
  const middle = there[Math.floor(there.length / 2)];
  const off = there.map((where) => Math.abs(where - middle)).sort((a, b) => a - b);
  return { guests: there.length, most: there.at(-1) - there[0], nine_in_ten: off[Math.floor(off.length * 0.9)], where: middle };
}
const says = (what) => console.log(JSON.stringify({ at: at(), ...what }));

for (const { after, what, guest, say, stall, look } of happens) {
  setTimeout(() => {
    if (say) all[guest].line.say(say);
    if (stall) {
      all[guest].player.stall(stall);
      all[guest].troubled = at();
    }
    const film = all[0].film;
    says({ what: what ?? `guest ${guest} runs dry for ${stall} s`, ...(look ? { ...apart(), moving: all.filter((one) => !one.player.paused).length, waits: film?.plays && film.since === null ? film.for : 0 } : {}) });
  }, after * 1000);
}
setTimeout(() => {
  says({
    what: "the end", opened: all.map((one) => one.opened), byes: all.map((one) => one.byes.join()), out: all.filter((one) => one.step.out).length,
    jumped: all.map((one) => one.player.jumped.length),
  });
  process.exit(0);
}, seconds * 1000);
