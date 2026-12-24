# Letter-Quest-Remastered-Solver

Start the game (windowed), then double-click `run.bat`. The best word is numbered on the tiles in
the order to click them, and the top five are listed with predicted damage. Close the
console window to stop.

It only looks at the game window and reads the game's data files; it changes nothing and clicks
nothing. Caches and the Python environment are in `%USERPROFILE%\.letterquest-overlay`.

## Handled automatically
- all letters, the six tile skins, crystals and special tiles (stone, cracked, plague, spike,
  poison, whirlwind, duplicator, flipped)
- enemy weaknesses, read from the enemy box on the right
- your overall damage multiplier, learned from "Recent Words" after you play
- the treasure chest guessing game: the best letter to click is framed, with its chance of being
  in the word and the chest words that still fit

## Gem pile
Gems depend only on the word's length and letters, not on crystals, books or upgrades, so at the
gem pile words are ranked by that.

## Auto mode
Click **Auto mode** at the top of the word list to switch it on or off; it always starts off. While
on, it types the suggested word once the board is settled and presses Enter to attack, or types the
suggested chest letter. It only does so while the game is the active window, and leaves the board
alone if you have already picked letters. It needs the game's attack key to be Enter (the default).
The game chooses which tile a typed letter uses, so in auto mode words are ranked by the tiles it
will really use.

When a boss appears, the game shows its details and ignores letters until that box is closed. Auto
mode closes it and carries on. If the game ignores the keys for another reason, auto mode keeps
trying every few seconds.

## Status line
The line under the buttons says what the overlay is doing:

- green: ready
- blue: auto mode is typing, attacking or closing a boss's details
- yellow: loading, reading, or waiting for the game
- red: it needs you, and says why (for example letters you picked yourself, or tiles it can't read)

## Moving the word list
Drag it anywhere inside the game window. The spot is remembered. The bar with **Auto mode** and
**Settings** stays visible all the time the game is active, also between turns and outside battles.
Auto mode waits while the settings window is open.

## Settings
Click **Settings** at the top right of the word list. Bonuses from equipped books and stage limits
aren't readable from the battle screen, so enter them there. They apply as soon as you save, and
are kept in `rules.json`.

| Setting | Meaning |
|---|---|
| Duality | words with double letters |
| Plurality | words ending in S |
| Quality | words containing QUA |
| Reversal | palindromes |
| Hexadic Hitting | six or more letters |
| Tee Time | each T |
| Precious Power | crystals do more |
| Shortest / longest word | stage limit: other words do no damage |
| Banned letters | stage limit, e.g. `AE` |

## Tests
`%USERPROFILE%\.letterquest-overlay\venv\Scripts\python -m unittest discover tests`
