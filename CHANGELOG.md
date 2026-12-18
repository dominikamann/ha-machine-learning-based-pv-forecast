# Changelog

## 1.0.1 – 2026-12-18

- Fixed: the nightly training started at 02:30:00 on every installation, so all of them asked
  Open-Meteo for weather history in the same second, and Open-Meteo answered *HTTP 429 Too many
  concurrent requests* (#4). The night run now starts at a fixed time between 01:00 and 03:30 that
  is derived from the installation, and the Sunday training 30 minutes after it.
- Fixed: when Open-Meteo failed the training of a plant that already had a model, the training
  was only tried again the next night. It is now tried again every hour until it succeeds; the
  current model keeps forecasting meanwhile.

## 1.0.0 – 2026-12-11

- Fixed: in the card's *Plants* view the actual-production lines used very light shades of the
  plant colours and were barely visible on a white background (#3). They now use dark shades of
  the same colours in a light theme and light shades in a dark theme, so they stand out against
  the forecast areas and the card background in both.

## 0.9.9 – 2026-11-25

- Fixed: between midnight and the moment this morning's forecast is recorded, the *Forecast curve*
  sensors still carried yesterday's morning forecast. The card's *Today* view therefore showed
  *Morning forecast 0 kWh*. The `morning` attribute now only holds rows of the current day, and
  `today.forecast_kwh` stays empty (shown as –) until the new morning forecast exists.

## 0.9.8 – 2026-11-24

- The `quarters` attribute of the *Forecast curve* sensors now covers the same 72 hours as
  `hourly` – from midnight today to the end of the day after tomorrow – instead of ending 24 hours
  from now (#1). The 15-minute values were already computed for these days; they were only cut
  off. The card's live curve therefore uses the 15-minute values for all three days. Toward the
  end of the 72 hours they carry less detail: Open-Meteo takes 15-minute radiation from regional
  models where they reach and interpolates hourly values beyond. The card's shared kW scale may
  now follow a 15-minute peak on tomorrow or the day after, and an hour that misses one of its
  quarters is drawn from the hourly value instead of being left out.

## 0.9.7 – 2026-11-17

- Fixed: the *Forecast error* sensors reported the actual value above P90 in 30–45 % of the 30 min,
  1 h and 6 h windows, although the band fits. Windows at night were scored as well, and an energy
  meter that counts a few Wh there (forecast 0 Wh) counted as a miss above P90 every time. Windows
  in which neither the forecast P90 nor the actual energy reach 0.5 % of the plant's power over the
  window (at most six hours) are left out now; real production on a dull winter day stays far
  above that. On a plant with five weeks of archive `above_p90_pct` went from 33–38 % to 6–13 %,
  `below_p10_pct` stays at 10–13 %; the error in percent barely changes.
- Fixed: the same meter noise lowered *in band* of the daily review (card, *Hit rate* sensors),
  because every night hour with a few Wh counted as a producing hour outside the band, and it let
  today's hit rate appear before two producing hours had passed. Both use the same rule now.
- Fixed: Weather Plus variants were fed the forecast visibility for tomorrow and the day after,
  although Open-Meteo archives no visibility for earlier model runs and the model never saw it for
  those days in training. Visibility is now left out beyond the first day, as in training. The
  forecast of plants on the Standard or Short term variant is unchanged.

## 0.9.6 – 2026-10-25

- Fixed: in dashboards with the classic *Masonry* layout the card showed its figures and legend
  but no charts. The card shared its styles with the dashboard, and the dashboard's own column
  rule squeezed the charts to zero height. The card now keeps its content and styles to itself.

## 0.9.5 – 2026-10-25

- Fixed: the tooltip of the card's *Plants* view showed only the plant under the mouse. It now
  lists every plant's own power for that hour, and today's actual power next to it up to now.

## 0.9.4 – 2026-10-25

- Fixed: dashboards showed *Configuration error* for the card while Open-Meteo was unreachable at
  startup. The card was only added to the frontend once the first weather forecast had arrived;
  it is now added as soon as the integration loads, whatever Open-Meteo does.
- Fewer *Training failed* notices after setting up. The first training downloads years of weather
  history, and several plants trained at the same time each downloaded all of it, which easily
  used up Open-Meteo's free hourly limit; plants now train one after another, so the next one
  takes the history from the cache. When the hourly or daily limit is hit anyway, training waits
  until the limit resets instead of retrying for five minutes and failing. Timeouts are retried
  like other Open-Meteo errors, and the repair notice only appears once training has failed
  because of Open-Meteo for a day.

## 0.9.3 – 2026-10-14

- Home Assistant no longer waits minutes for an overloaded Open-Meteo at startup. The first
  weather download gives up at the first error (20 s timeout) and the integration's setup is
  retried in the background; the patient retries stay for the running forecasts and training.

## 0.9.2 – 2026-10-14

- Fixed: after a weak first morning hour the whole day was forecast too low. The decay of the live
  correction was learned from only a day or two of archived forecasts; when those came from a
  version that was too low all day, the longest decay (6 hours) always won, and a hazy 9 o'clock
  hour still lowered the 15 o'clock forecast by about 25 %. The decay and the weight of the day so
  far are now learned only from two weeks of archived days on (until then the defaults from the
  backtest apply: one hour and 0.6), and the decay is capped at three hours.
- Fixed: the card's *Today* view showed a hit rate of 0 % and "166 % too optimistic" after the
  first producing hour. The hit rate, its direction and the hours in range now wait for two
  finished producing hours and 10 % of the day's energy (forecast or actual); until then they read
  "too early to judge". New attribute `too_early` in `today`.
- Fixed: a plant whose source sensor was missing (e.g. its integration still starting) dropped
  out of the forecast until it was back – the total, evcc and the Energy dashboard then showed
  only the other plants, and a morning forecast frozen at that moment lacked the plant for the
  whole day. The plant is now forecast on without the live correction; the total's actual
  production waits for every plant.
- The band calibration also waits for two weeks of morning forecasts (was about a week of hours).
- The Energy dashboard shows the same live-corrected forecast as the sensors and evcc (the
  hours covered by the 15-minute forecast are summed from it).
- The plant setup rejects a sensor that already belongs to another plant (the total would count
  it twice), a name another plant already has, and the name "Total".
- The last hour of the 15-minute forecast is no longer too high when the data ends within it.
- The card renders only when one of its forecast sensors changes, not on every state change in
  Home Assistant.
- README links are absolute, so HACS shows the license badge.

## 0.9.1 – 2026-10-13

- Fixed: when Open-Meteo answered with an error page instead of data (its rate limit or a server
  error behind a proxy), training stopped at once with "unexpected character". Such answers are
  now waited out and retried like the rate limit, and the error names the HTTP status. Training
  that still fails is retried every hour as before.

## 0.9.0 – 2026-10-13

- **Capped plants are no longer forecast too low.** Hours at an export or inverter limit used to
  be dropped before training, which left only the weaker hours at high irradiance: in a test with
  a plant capped at 60 % of its peak the forecast was 5 % too low in the capped hours and 2 % over
  the year. These hours now stay in; the configured limit caps every forecast value instead
  (P10–P90, after the correction, the short-term adjustment and the band). The automatic plateau
  detection is gone, the model learns a fixed cap from the data.
- Fixed: a quantile model whose quantile sat exactly on many equal values (hours at a cap) never
  learned anything and stayed at that value – the P90 of a capped plant was the cap all day long.
  Such a model now starts from the mean. Other plants are unaffected (bit-identical models).
- **Model variants**: every week four variants are trained and scored on the same last 60 days –
  Standard, Weather Plus (also humidity, dew point, rain, wind and visibility), Short term (recent
  days count more: a 90-day half-life instead of a year) and Short term Weather Plus. A plant
  switches to another variant only when it is at least 2 % better and consistently so over the
  holdout days. New diagnostic sensor *Model variant* with every variant's score; new option
  *Test model variants* (on by default), off trains only the standard variant.
- **Variants and promotion are judged on the whole P10–P90 band** (quantile score, an estimate of
  the CRPS) instead of the P50 error alone. The variant scores are in % of the actual energy and
  equal the plain P50 error when the band has no width.
- **The correction layer is only switched on when it reliably helps.** It must now be at least
  2 % better than the plain model and consistently so over the 14 validation days (the same test
  as for model variants); before, any gain counted. In a test where the model was right on
  average, the old rule switched on a correction for a quarter of the plants, and it made the
  forecast about 15 % worse on fresh weather – it had learned the weather of individual days.
  The correction is also fitted weighted by energy, so noisy dim hours count less.
- Forecast error sensors also check the P10–P90 band per horizon: `below_p10_pct` and
  `above_p90_pct` (about 10 % each is right) and `score_pct` (P50 and band together).
- Card: the forecast line and its P10–P90 range now also cover today's past hours, showing what
  the live forecast expected for each hour shortly before it began (from the archived next-hour
  forecasts), next to the morning forecast and the actual bars.
- Card: plant names and the card title are escaped before they go into the page, and the card
  only uses this integration's sensors (before, any entity with the same attributes was picked up,
  and its text could run as code in the dashboard).
- Trained models are stored as plain arrays (`.npz`) instead of pickles: they load without running
  code and survive updates of the integration. Training stops when Home Assistant shuts down or
  the integration reloads, instead of running on for minutes in the background.
- Backtest tool: scores each forecast lead against the physics baseline and persistence, with the
  quantile score and the band coverage, knows the plant's limit, leaves out days the plant was
  off and can cache the weather; the README has a new *Evaluation* section from it.
- Backtest on two real plants over a year: as accurate as 0.8.0 (identical for the uncapped plant;
  the 600 W cap of the other rarely binds in hourly values, so the limit fix changes little there).
- After the update every plant retrains once, and the training weather is downloaded once more
  with the extra variables (a few minutes, cached afterwards).

## 0.8.0 – 2026-10-13

- Forecast: the **P10–P90 band is calibrated per plant**. Every night the morning forecasts of the
  last 60 days are compared with what was produced: about a tenth of the hours should fall below
  P10 and a tenth above P90. Each half of the band is widened or narrowed by half of what was off
  (from about a week of data on). In a backtest over a year this kept a well calibrated plant as
  sharp as before (74 → 78 % of the hours in the band) and helped a plant with outages a lot
  (56 → 64 %, P10 error 36 → 28).
- The archive keeps the band scale each morning forecast was issued with, so the calibration
  does not feed on itself; existing archives are migrated.

## 0.7.0 – 2026-10-13

- Forecast: the short-term correction also uses **the day so far**. If today's production has been
  above or below the forecast since midnight, the next hours lean that way – gently, the more the
  further the day has gone, and fading over about four hours so a weather change in the afternoon
  does little harm. In a backtest over a year on two plants this lowered the error 2–3 hours ahead
  by about 0.2 points (significant), and the error over all horizons by 0.1 points.
- Each plant learns how much to trust the day so far (weight and decay) from its own archive every
  night, once about two weeks of data are there; until then the backtested defaults apply.
- The live correction fades after about 60 instead of 90 minutes by default (also learned per
  plant, as before).
- The archive records the day so far with every forecast; existing archives are migrated, not
  replaced.

## 0.6.3 – 2026-10-13

- Card: the forecast is drawn as a line instead of a filled area, so the actual bars stand out.
- Card: for today the forecast line starts at the current hour and uses the values corrected by
  the current production – the ones evcc and the sensors get. Before, the chart showed the
  uncorrected values, also for past hours, so the live correction was invisible.

## 0.6.2 – 2026-10-13

- Card, Today and Review: below the hit rate, which way the morning forecast was off – ▲ too
  pessimistic (more came) or ▼ too optimistic (less came), "on target" within ±3 %.
- Hit rate 7 days: new `tendency_pct` attribute, the signed deviation of the morning forecasts over
  the week, weighted by energy (+ too optimistic, − too pessimistic).
- Review days and the `today` attribute carry the signed `deviation_pct`.

## 0.6.1 – 2026-10-13

- The accuracy sensors are now called **Forecast error** (German: *Prognosefehler*): they show
  the deviation in %, lower is better, and "Accuracy 22 %" read like a poor score. Existing
  installations keep their entity IDs.

## 0.6.0 – 2026-10-13

- Card: new **Today** view – today's chart with the production so far, the expected total (so far
  plus the live forecast for the rest of the day), the morning forecast and the hit rate and hours
  in range for the hours finished so far. Cards set to `view: today` show it again.
- Card: `views:` chooses which tabs are shown and in which order, e.g. `views: [today, review]`.
  With a single view the tab bar is hidden.
- Forecast curve sensor: new `today` attribute (actual so far, morning forecast, hit rate, hours
  in range, scored until the last finished hour).

## 0.5.4 – 2026-10-12

- Card: removed the "Rest of today" view; cards set to `view: today` show the overview.
- Card: weather symbols only for hours with sun. A clear night sky has the same weather code as a
  sunny hour and showed up as a sun in the evening.

## 0.5.3 – 2026-10-12

- Card, Plants view: today's actual production per plant as light lines over the forecast areas,
  and the actual energy so far next to today's forecast in the table.
- Card: weather symbols sit above the top grid line instead of on it.

## 0.5.2 – 2026-10-12

- Card on narrow screens: weather symbols spaced by the available width, weekday names instead of
  "Tomorrow" / "Day after tomorrow", tab names fit.
- README: reload the dashboard after an update.

## 0.5.1 – 2026-10-12

- Card: the Plants view now really stacks the plants (each band sits on the plants before it;
  the tooltip shows each plant's own power).
- Card: weather symbols one row below the day labels in continuous charts, so they no longer
  overlap.
- README screenshots with weather symbols and the Plants view.

## 0.5.0 – 2026-10-12

- Card: the weather in a subtle way – prevailing weather and highest temperature next to each day,
  small monochrome weather symbols (sun, clouds, rain, snow, fog, thunder) along the top of the
  charts. The forecast curve's hourly rows carry the WMO weather code (`wc`) and temperature (`t`).
- Snow: sunny hours with snow on the ground are no longer discarded as outages, so the model learns
  how snow on the panels lowers production.
- README images load in HACS too (absolute URLs).
- Card: new **Plants** view – the next days per plant, stacked, with a table of daily energy per
  plant and in total. The forecast curve names its plant (`plant` attribute).
- README: evcc example with `interval: 15m`, so evcc picks up the 15-minute updates.
- Card: charts always fit the card width, also when a dashboard column becomes narrower after
  loading (phones).

## 0.4.2 – 2026-10-12

- Fix: the card sometimes showed "Custom element doesn't exist: ml-pv-forecast-card". It loaded
  before Home Assistant had set up its element registry and was lost; it now registers once Home
  Assistant is ready.

## 0.4.1 – 2026-10-12

- Card: days of the overview stacked vertically (readable on phones), a full-width tab bar with
  short names, `layout: timeline` for all days in one continuous chart, compact day headings,
  sun hours detected relative to the day's peak.
- README with screenshots.

## 0.4.0 – 2026-10-12

- Card with four views: **Overview**, **Day by day** (rotates through today, tomorrow and the day
  after every `interval` seconds), **Rest of today** (what is still to come, in 15-minute
  steps, with peak hour and end of production) and **Review** (step back through the last 7 days:
  morning forecast against actual production, hit rate, hours in range). `view:` and `tabs:` to
  use single views as separate cards. No title unless `title:` is set.
- New sensors per plant and in total: **Hit rate yesterday** and **Hit rate 7 days**.
- Overview shows one chart per day covering only the hours with sun (nights are left out), all
  on one kW scale, with the day's totals above each chart; no nested card frame; own legend.
- Fix: forecast curve attributes contained numpy numbers, which broke templates.

## 0.3.3 – 2026-10-12

- Card: blue forecast, green actual, violet morning forecast; P10/P90 as one legend entry;
  day separators and the *now* line without misplaced label boxes.
- Actual production of the last 10 days is taken from Home Assistant's 5-minute statistics at
  start-up, so charts and *Production today* are complete right after installing.
- The morning forecast is only frozen before 10:00; after a later start that day has none instead
  of a misleading afternoon forecast.

## 0.3.2 – 2026-10-12

- *Production now* is available right after a restart for plants measured by an energy meter
  (recent readings are taken from the recorder) instead of 1–2 minutes later.
- New action `ml_pv_forecast.retrain` to train one or all plants right away.

## 0.3.1 – 2026-10-12

- New sensors per plant and in total: **Production now** (W, live sum of the source sensors;
  derived from the meter for energy sensors) and **Production today** (kWh). Both have long-term
  statistics, so actual and forecast can be charted side by side without template sensors.
- Status sensor shows the history range as unknown (instead of 0 days) for models trained before
  0.3.0, until their next training.

## 0.3.0 – 2026-10-12

- Dashboard card `custom:ml-pv-forecast-card` (based on apexcharts-card): today's actual
  production, this morning's and the live forecast, P10–P90 range and daily totals for up to
  three days. The forecast curve sensor now carries today's actual production and the daily totals.
- Clearer plant setup: choose power or energy first, only matching sensors are offered, hints for
  hybrid inverters and smart plugs, confirmation for power sensors that go negative.
- First training starts once Home Assistant has started; plants whose sensor was missing are
  retrained as soon as it appears (instead of the next night).
- Progress of downloads and training in the log.
- Weather cache on fixed 90-day boundaries: shared by all plants and every retraining (one more
  download after the update).
- Status sensor shows the covered history (`history_from`, `history_days`, `full_year`).

## 0.2.1 – 2026-10-12

- Fix: models saved by 0.1.x were treated as current after the update and kept in use instead of
  being retrained with the new weather inputs.

## 0.2.0 – 2026-10-12

- Forecasts use five weather models (best match, DWD ICON, Météo-France, ECMWF, NOAA GFS) with
  their mean and spread as inputs.
- Training per lead time with Open-Meteo's previous model runs: tomorrow's daily error on two real
  plants dropped from 20.8 % / 24.8 % to 11.7 % / 13.6 %.
- Models from older versions are retrained automatically after the update.
- Waits and retries when Open-Meteo's per-minute request limit is reached.
- No repair issue for sensors that appear shortly after Home Assistant started; forecasts refresh
  as soon as Home Assistant has started.
- Backtest reports same-day and day-ahead errors.

## 0.1.2 – 2026-10-12

- Fix: a plant added while the integration was still starting up was ignored until the next
  restart.
- Accuracy sensors show *unknown* with `status: collecting` until the first nightly evaluation
  instead of *unavailable*.
- All eight brand images (icon and logo, light and dark, 1x and 2x).
- German name of the day-ahead accuracy sensor clarified.

## 0.1.1 – 2026-10-12

- Runs on Home Assistant OS: replaced scikit-learn (no wheels for musl/aarch64) with a built-in
  numpy gradient boosting; the only extra dependency is scipy. Saved models move from `.joblib`
  to `.pkl` and are retrained once.
- Integration icon (shown from Home Assistant 2026.3).
- Backtest script runs from a checkout as documented.
- README: how to choose the right production sensor.

## 0.1.0 – 2026-10-12

- First version: geometry-free per-plant PV forecast learned from recorder history and Open-Meteo,
  nowcasting, self-evaluation with correction layer, Energy dashboard, evcc endpoint.
