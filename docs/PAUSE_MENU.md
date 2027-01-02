# Unified Anti-Phantom Pause Menu

`core/mk_pause.h` is the shared pause/restart/quit state machine used by
Monokernel Iso games on phones and desktop/TV. It is header-only C99 and adds no
runtime allocation or renderer dependency.

## Safety contract

- **Pause-entry guard: 0.35 s.** Buffered gameplay buttons, stick bumps, and
  controller chatter cannot move the cursor or activate an item as pause opens.
- **Two-step destructive confirmation.** Restart Map/Sector, Restart Game, Next
  Map, Load Save, and Quit Game first ARM. They do not execute on the first
  press or tap.
- **Bounce guard: 0.30 s.** An immediate double press/tap is absorbed instead of
  confirming the armed action.
- **Deliberate second press/tap.** After the bounce guard, a second press within
  **4.0 s** executes exactly the armed item. The visible highlight, confirmation
  label, pulse, and remaining-time bar make the armed state explicit.
- **Safe cancellation.** Cursor movement, B/Back, Start, or tapping outside the
  buttons disarms without executing. Confirmation also expires after 4.0 s.
- **Safe items stay immediate.** Resume and non-destructive utilities such as
  Quick Save do not require confirmation.
- **Hold-to-exit remains deliberate.** Desktop/TV keeps the separate 2 s Guide or
  Back+Start hold and progress bar. Guide/Back no longer fights the pause menu
  while that hold is in progress.

## State and geometry

`MkPauseMenu` owns cursor, armed index, entry/bounce timers, confirmation time,
pulse time, and queued touch/disarm events. `mk_pause_step()` returns one of:
`NONE`, `MOVED`, `ARMED`, `DISARMED`, `BLOCKED`, `RESUME`, or `TRIGGER`.
`TRIGGER` returns the exact item index through `out_action`.

`mk_pause_compute_layout()` is the single source of truth for the modal card and
button rectangles. `mk_pause_hit_button()` uses that same layout for touch and
mouse hit-testing, so rendered buttons and accepted tap targets cannot drift
apart. `MkPauseTone` supplies safe/warn/utility/danger colors.

## Game integration

- **Astral Breach:** TV has Resume, Restart Sector, Restart Game, and hold-to-exit;
  Android adds Quit Game.
- **Snowball Showdown:** TV has Resume and Restart Game plus hold-to-exit;
  Android adds Quit Game.
- **Bastion Breach:** TV has Resume, Restart Map, Restart Game, Next Map, and
  hold-to-exit; Android adds Quit Game.
- **Maskward:** Resume, Restart Game, Quick Save, Load Save, and Quit Game.
  Quick Save is immediate; Restart, Load, and Quit require confirmation. Its
  Java Activity calls the same C state machine through JNI and advances it at
  approximately 60 Hz while the menu is open. Disabled Load Save rows are skipped
  when no save exists.

Pause entry must call `mk_pause_open()` from every route: Start/Guide/Back, the
on-screen MENU pill, and Android Back. Touch buttons use `mk_pause_queue_tap()`;
outside taps use `mk_pause_queue_disarm()`. Game-specific code executes an action
only after `MK_PAUSE_TRIGGER`.

## Verification

- `iso-engine/tests/test_core.c` covers entry blocking, arming, bounce rejection,
  cancellation, deliberate controller confirmation, touch confirmation, safe
  immediate actions, and layout hit-testing.
- Astral and Snowball add full game-loop restart tests proving that phantom input
  cannot reset state and that a deliberate second press restarts while preserving
  the squad. Bastion has the equivalent map/campaign test.
- Strict C99, ASan/UBSan, and all game render scenes pass with `err=0x0`.
- Live phone checks cover menu entry, armed display, true double-tap rejection,
  disarm/resume, and deliberate restart in all four games. An isolated Xvfb
  desktop display was used for TV-layout verification without interrupting an
  active family game.
