# Annotation effort

- Task: one image within one trial, finished when the user pressed Done
  (`task_complete`). Images never marked Done are listed as incomplete and
  excluded from the averages.
- Visit: from opening the image (`task_start`) to leaving it (`task_leave`)
  or pressing Done. Time spent on other images between visits is not counted;
  visits after the final Done are not counted.
- Total time: sum of the visit durations (wall clock). Always reported.
- Model waiting: from each `sam_request` to its `sam_response` / `sam_error`,
  and from each `detect_request` (object finder) to its `detect_response` /
  `detect_error`
  (one request at a time; the UI blocks a second one). Waiting for the model
  is part of the task: it is never counted as hidden or idle time, so a slow
  model makes the assisted mode slower, not faster.
- Paused time: between `pause` and `resume` (explicit Pause button). A pause
  is a deliberate break and is excluded even if a model request is running.
- Hidden time: between `visibility_hidden` and `visibility_visible` (tab or
  window not visible), minus pauses and model waiting.
- Idle time: in a gap between two consecutive events, the part not covered by
  pause, hidden or model waiting counts at most --idle seconds as work.
- Active time: total - paused - hidden - idle excess (model waiting included).
- model_wait_s: model waiting inside the counted time (server-side event
  times); model_wait_client_s: sum of the browser-measured round trips.
- Clicks: `pointer_down` events on the canvas (includes correction handles).

| mode | tasks | objects | total s | active s | paused s | total s / object | active s / object | clicks / object | model wait s | accepted / rejected |
|---|---|---|---|---|---|---|---|---|---|---|
| assisted | 12 | 13 | 1069.15 | 445.4 | 594.54 | 82.24 | 34.26 | 2.92 | 15.28 | 13 / 3 |

Incomplete tasks (excluded): 0
