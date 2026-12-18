// Replays recorded human games on game.js and reports what happened, so a recording only counts
// if the rules reproduce its score and death exactly.
//
//   echo '[{"seed": 2147483648, "moves": [[0, "up"], [9, "up"]], "ticks": 40}, ...]' | node eval/replay_human.js
//
// A move [t, dir] is applied before tick t (ticks counted from 0 at the start of the game),
// exactly as index.html applies key presses between ticks.
'use strict';
const path = require('path');
const { Game } = require(path.join(__dirname, '..', 'lane-hopper', 'game.js'));
const DT = 1 / 60;

function replay({ seed, moves, ticks }) {
  const game = new Game({ seed });
  game.start();
  let m = 0, t = 0;
  // Play past the recorded length a little, so a recording that ends too early is caught too.
  for (; t < ticks + 600 && game.status === 'play'; t++) {
    while (m < moves.length && moves[m][0] === t) game.move(moves[m++][1]);
    game.step(DT);
  }
  return { score: game.maxRow, coins: game.coins, death_cause: game.deathCause, ticks: t };
}

let input = '';
process.stdin.on('data', d => { input += d; });
process.stdin.on('end', () => process.stdout.write(JSON.stringify(JSON.parse(input).map(replay))));
