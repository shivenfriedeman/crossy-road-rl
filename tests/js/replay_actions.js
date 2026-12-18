// Replays a list of env actions on game.js directly, without rl_api.js, so the tests can check that
// the RL interface plays by exactly the same rules as the game.
//   echo '{"seed": 1, "actions": [1, 0, 3], "ticksPerStep": 12, "dt": 0.0166}' | node tests/js/replay_actions.js
'use strict';
const path = require('path');
const { Game } = require(path.join(__dirname, '..', '..', 'lane-hopper', 'game.js'));
const DIRS = [null, 'up', 'down', 'left', 'right'];
let input = '';
process.stdin.on('data', d => { input += d; });
process.stdin.on('end', () => {
  const { seed, actions, ticksPerStep, dt } = JSON.parse(input);
  const game = new Game({ seed });
  game.start();
  const out = [];
  for (const a of actions) {
    if (DIRS[a]) game.move(DIRS[a]);
    for (let t = 0; t < ticksPerStep && game.status === 'play'; t++) game.step(dt);
    out.push([game.maxRow, game.coins, game.deathCause, game.player.row]);
    if (game.status === 'over') break;
  }
  process.stdout.write(JSON.stringify(out));
});
